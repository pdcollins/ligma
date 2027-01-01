//! Embedded Wiki-style Knowledge Base for ligma.
//! Provides searchable, cross-linked documentation covering supported models, diffusion
//! concepts, local LLMs, hardware & VRAM trade-offs, every project/work-item setting,
//! keyboard shortcuts, and the full dependency stack.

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
        summary: "Architecture overview: how the native Rust UI orchestrates Vision I2T, local LLM prompt expansion, and PyTorch diffusion + audio workers.",
        sections: &[
            KbSection {
                heading: "What ligma Is",
                body: "ligma (Local Image Generation and Media Application) is a native desktop studio built in Rust with the Rune GPU UI engine. Every project is a portable folder containing a `project.json` manifest alongside `assets/`, `prompts/`, and `outputs/` — exportable anytime as a checksummed `.ligma-bundle` archive.",
            },
            KbSection {
                heading: "Immutable Work-Item Queue & Queue Behavior",
                body: "Click **`+`** on any work item (or **Right-click → Add to Queue**) to append an **immutable snapshot** of its current parameters (prompt, model, tuning, inputs, audio config, and frozen upstream dependencies) to the bottom-right **Working Queue**. You can immediately edit the work item in your project and click **`+`** again to queue multiple distinct snapshots from a single work item, or click **`-`** beside any staged entry to remove it. Every item keeps its individual row across three separated sections — **`IN PROGRESS`** (active item at the top), **`QUEUED`** (submitted items waiting their turn + staged **Next Batch** items), and **`COMPLETED`** (finished items moving to the bottom with click-to-preview and mid-run **Clear Done**).\n\
• **Per-Item Kill & OOM Protection**: While a multi-item batch is running, click **`Kill Item`** on the active row to immediately terminate the Python worker child (reclaiming RAM/VRAM right away, skipping only that item's downstream dependents, and respawning a clean worker so the rest of the batch continues), click **`Stop All`** to cancel the entire batch, or click **`x`** beside any waiting submitted item to cancel it before it starts. On Linux, worker subprocesses also run with raised `oom_score_adj` and a proactive host-RAM watchdog so a runaway model aborts cleanly instead of taking down the desktop app.\n\
• **Queue Behavior (`Settings → Queue Behavior`)**: You can keep adding (`+`) and removing (`-`) queued items even while a batch is actively generating:\n\
  - **Batching (Default)**: Items added while a queue is running wait until the active run finishes and you click **Run Queue** again (or pipeline a second batch to a LAN server). This is the default because batching lets ligma group items by model to reuse loaded pipelines and run Vision I2T / Local LLM expansion once per batch.\n\
  - **Continuous**: Items added after the queue was started automatically start generating as soon as the active local run completes—or immediately stream to a connected LAN server (unless you click **Cancel**). **Trade-off**: pipelines are not reused across run boundaries (models may reload between runs), and newly added items cannot be grouped with already-running items.",
            },
            KbSection {
                heading: "Three-Phase Execution + Post-Video Audio Pipeline",
                body: "When you click Run Queue, ligma resolves all queued immutable snapshots and their dependencies into a topological DAG (grouping consecutive items within each batch that share the same model for fast pipeline reuse) and executes in three VRAM-safe phases:\n\
1. Phase 0 (Optional Vision LLM Image-to-Text): If Vision LLM is enabled with `Auto-Generate on Queue`, ligma boots `llama-server` with `--mmproj` on loopback (`127.0.0.1`), captions attached reference images into concise descriptions (skipping unchanged hashes), and shuts down to free 100% of VRAM.\n\
2. Phase 1 (Optional Local LLM Prompt & Audio Expansion): If any queued item enables `Prompt Expansion` (primary or Audio), ligma boots `llama-server` (`127.0.0.1:<free_port>`), refines each prompt using model-specific encoder-aligned contracts and structured JSON schemas (Ideogram 4.6), saves the result separately so your original prompt is never overwritten, and shuts down to release 100% of VRAM.\n\
3. Phase 2 (Python Diffusion + Post-Video Audio & FFmpeg Merge): ligma launches `worker/main.py` inside your `.venv/` over JSONL stdio, streams live step progress, captures full tracebacks/stderr on error, and automatically continues independent work items even if one fails. For Video items with `Audio` enabled, the worker unloads the video pipeline first, runs the audio adapter conditioned on exact probed duration/FPS (and rendered video frames for V2A Foley), and muxes the soundtrack into the final MP4 via FFmpeg.",
            },
            KbSection {
                heading: "Simple vs. Advanced Mode",
                body: "Every JSON configuration (Application Config, System Config, Work Item Tuning, and Audio Tuning) opens in Simple mode by default — showing only dropdowns, toggles, sliders, and fields relevant to your chosen model. Flip to Advanced anytime to inspect or edit the underlying raw JSON directly.",
            },
        ],
        related: &[
            "hardware",
            "models",
            "work-items",
            "shortcuts",
            "dependencies",
        ],
    },
    KbArticle {
        id: "hardware",
        category: "Getting Started",
        title: "Hardware, GPUs & VRAM Guide",
        summary: "Understanding VRAM vs. System RAM, GPU architectures (Ampere/Ada/Blackwell/MPS/ROCm), and proven settings across 4–48+ GB VRAM tiers.",
        sections: &[
            KbSection {
                heading: "Why VRAM Matters Most",
                body: "Modern 6B–32B image and video checkpoints weigh 12–62 GB in bfloat16. GPU VRAM is ultra-fast (~600–1000 GB/s), while system RAM is much larger (32–128 GB) over PCIe (~16–32 GB/s). Offloading lets a 12 GB GPU run 38 GB+ models by keeping inactive layers in system RAM and streaming active layers to VRAM on demand.",
            },
            KbSection {
                heading: "GPU Architecture Features",
                body: "• NVIDIA Turing (RTX 2060–2080 Ti, sm_75): Supports FP16 tensor cores, NO native bfloat16 — use Precision = float16.\n\
• NVIDIA Ampere (RTX 3060–3090, RTX 3080 Ti 12 GB, sm_86): Native bfloat16 + TF32. No native FP8 — prefer BF16 + offload or 4-bit NF4.\n\
• NVIDIA Ada Lovelace (RTX 4060–4090, sm_89) & Blackwell (RTX 5070–5090, sm_120): Native BF16, TF32, and FP8.\n\
• Apple Silicon (M1–M5+ Pro/Max/Ultra): Uses unified memory (~75% of RAM usable by Metal GPU) over PyTorch **MPS** (with automatic `PYTORCH_ENABLE_MPS_FALLBACK=1` and dynamic per-process Metal memory capping) or native **MLX** (`mflux`, `mlx-video`, `mlx-audio`, `SeedVR2`). M2+ supports native BF16; M1 works best in FP16. **Offload Mode = Staged Unload (Unified Memory)** performs true stage-by-stage component loading and RAM eviction across every Diffusers and ModularPipeline adapter (so `MiniMax-H3` peaks at ~70–77 GB instead of ~134 GB, and `Wan 2.2 A14B` peaks at ~28 GB instead of ~65 GB), paired with **4-bit / 8-bit MLX** quantization (never CUDA-only `bitsandbytes` NF4 or FP8). A macOS VM pressure & swap watchdog automatically terminates runaway workers before swap exhaustion can panic the OS.\n\
• AMD ROCm (RX 7800/7900 XT/XTX, 9070 XT): Supported on Linux with ROCm PyTorch wheels.",
            },
            KbSection {
                heading: "Proven Settings by VRAM Tier",
                body: "• 4–8 GB VRAM (RTX 2060 / 3060 8G / 4060 8G / 16 GB Mac): Great for `SD 1.5`, `SDXL` / `SDXL-Turbo`, `FLUX.2-klein-4B` (Sequential CPU Offload), `LTX-Video 2B`, `AudioLDM 2`, `MusicGen Small`, and `Bark`. Enable VAE Tiling + VAE Slicing.\n\
• 10–16 GB VRAM (e.g. RTX 3080 Ti 12 GB / 4070 / 4080 + 32–64 GB RAM): Use Sequential CPU Offload or Group Leaf Offload (`group_offload_use_stream: false`) + VAE Tiling + VAE Slicing + `max_reference_dim: 768–1024`. Runs `FLUX.3 Image Klein` (with offload or GGUF/FP8), `FLUX.2-klein-9b-kv`, `Z-Image-Turbo`, `SD 3.5`, `Qwen-Image-Edit` GGUF, `Wan 2.2 TI2V-5B`, `Wan 2.2 I2V-A14B` GGUF (paired High + Low Noise Q4_K_M/Q5_K_M), `CogVideoX-2b/5b`, `HunyuanVideo-1.5`, and `MMAudio`. For `Ideogram 4.6` or `FLUX.2-dev`, 4-bit NF4 + Model CPU Offload is much faster than unquantized sequential offload.\n\
• 20–24 GB VRAM (RTX 3090 / 4090 / 32 GB Mac): Model CPU Offload runs `FLUX.3 Image Klein`, `FLUX.1`, `FLUX.2-klein`, `Qwen-Image`, `HiDream-I1`, `Wan 2.2 TI2V-5B`, `LTX-2.x`, and `HunyuanVideo-1.5` swiftly.\n\
• 32–48+ GB VRAM (RTX 5090 / A6000 / 64 GB+ Mac): Set Offload Mode = None for maximum speed on most image/video models (keep offload ON for 61.7 GB `MiniMax-H3`).",
            },
        ],
        related: &["system-config", "models", "diffusion"],
    },
    KbArticle {
        id: "models",
        category: "Models",
        title: "Supported Models Deep Dive",
        summary: "How ligma's 25 supported image, video, and audio adapters work — and how auto-detection handles custom fine-tunes.",
        sections: &[
            KbSection {
                heading: "Models, Adapters & Custom Fine-Tunes",
                body: "Each model family in Hugging Face `diffusers` or `transformers` has its own Python pipeline class and parameter contract (for example, `Ideogram 4.6` expects nested `reference_images=[[...]]`, `Qwen-Image-Edit` requires `true_cfg_scale` + `negative_prompt`, `LTX-2` outputs synchronized video + audio on an `8n+1` frame grid, and `Wan 2.2` loads an FP32 VAE). ligma inspects `model_index.json` / `modular_model_index.json` / `config.json` on disk so even custom-named community fine-tunes auto-route to the right adapter.",
            },
            KbSection {
                heading: "FLUX.3 Image Klein, FLUX.2-klein, FLUX.1 / Kontext & FLUX.2-dev",
                body: "• FLUX.3 Image Klein (`flux-3-image-klein` / `flux-3-image-klein-base`): 5.6B flow-matching DiT + Qwen3-VL-4B (`Flux3DistilledModularPipeline` / `Flux3ModularPipeline` & native Apple Silicon `mflux`, 16 px grid up to 2K/4K). Distilled runs in 16 steps without CFG; Base runs 50 steps with CFG `3.5` + negative prompts. Supports T2I, up to 10-ref editing, optional `0–1000` bounding-box layout JSON, GGUF/4-bit NF4, and LoRA stacking.\n\
• FLUX.2-klein (4B / 9B-KV / Base): Step-distilled 4–8 step flow-matching image & multi-ref editing (`Flux2KleinKVPipeline` / `Flux2KleinPipeline`, 16 px grid) with full LoRA stacking support (9B LoRAs match 9B/9B-KV/base-9B; 4B LoRAs match 4B).\n\
• FLUX.1 (dev / schnell) & FLUX.1-Kontext-dev: 12B rectified-flow T2I/img2img (`FluxPipeline` / `FluxImg2ImgPipeline`, `schnell` 4 steps, `dev` 28 steps CFG 3.5) and surgical single-ref editing (`FluxKontextPipeline`, CFG 2.5). Supports LoRA, GGUF, and 4-bit NF4.\n\
• FLUX.2-dev: 32B flagship DiT + Mistral 3 encoder (`Flux2Pipeline`, 28–50 steps, CFG 4.0, multi-reference `image=[...]`). Use 4-bit NF4 (`diffusers/FLUX.2-dev-bnb-4bit`) + offload on 16–24 GB GPUs.",
            },
            KbSection {
                heading: "Stable Diffusion XL (SDXL), SD 3.5 & SD 1.5",
                body: "• SDXL (`stable-diffusion-xl-base-1.0` + community fine-tunes like `RealVisXL`, `Juggernaut-XL`, `Pony`, `SDXL-Turbo`): Fast ~3.5B T2I & img2img running smoothly on 6–8 GB VRAM with negative prompts, schedulers (DPM++ 2M Karras, Euler Ancestral, UniPC), and LoRAs.\n\
• SD 3.5 (`Large`, `Large-Turbo`, `Medium`): 2.5B–8.1B MMDiT-X with CLIP + T5-XXL, negative prompts, flow shift, LoRA, GGUF, img2img, and 4-bit NF4.\n\
• SD 1.5 (`stable-diffusion-v1-5` + fine-tunes): Classic ultra-lightweight 512–768 px T2I/img2img running on 4–6 GB VRAM.",
            },
            KbSection {
                heading: "Z-Image / Turbo, Qwen-Image / 2.1, Ideogram 4.6 & HiDream-I1",
                body: "• Z-Image & Z-Image-Turbo (`Tongyi-MAI`): Compact 6B Apache 2.0 single-stream DiT (`ZImagePipeline` / `ZImageImg2ImgPipeline`). `Z-Image-Turbo` produces sharp photorealism & bilingual text in 8 steps; `Z-Image` base adds negative prompts + CFG.\n\
• Qwen-Image / 2.1 & Qwen-Image-Edit: `Qwen-Image-2.1` (7B `QwenImage21Pipeline`) unifies T2I and up to 10-ref editing (`<image1>` tokens); `Qwen-Image-2512` (`QwenImagePipeline`) and `Qwen-Image-Edit-2511` (`QwenImageEditPlusPipeline`, `Picture 1` tokens) use `True CFG Scale` (~4.0) + `Negative Prompt` and support GGUF quants.\n\
• Ideogram 4.6-dev (Gated): Typography, structured 0–1000 bbox JSON layout prompts (and `instruction_caption` edit JSON), 32 px grid, 4-bit NF4 / leaf-level offload, and TurboTime LoRA.\n\
• HiDream-I1 (`Full` / `Dev` / `Fast`): 17B MIT-licensed sparse DiT (`HiDreamImagePipeline`, `max_sequence_length=256`) with Llama-3.1 + T5 + CLIP; supports 4-bit NF4 and LoRA.",
            },
            KbSection {
                heading: "Video Models: Wan 2.2, MiniMax-H3, LTX-2 / LTX-Video, HunyuanVideo & CogVideoX",
                body: "• Wan 2.2 / 2.1 (`TI2V-5B`, `I2V-A14B`, `T2V-A14B`, Diffusers & GGUF): Pure T2V (`WanPipeline`) plus I2V and FLF2V (`WanImageToVideoPipeline`) with FP32 `AutoencoderKLWan`, `4n+1` frames, UniPC/FlowMatch schedulers, dual CFG on A14B, and automatic paired High-Noise + Low-Noise GGUF loading for A14B MoE checkpoints. Note: `Wan2.2-TI2V-5B` uses first-frame timestep masking (`expand_timesteps`), so use `Wan2.2-I2V-A14B` (Diffusers or GGUF) or `MiniMax-H3` for First -> Last Frame bridging.\n\
• MiniMax-H3 (`MiniMaxAI/MiniMax-H3`): Omni-modal `ModularPipeline` (`t2va`, `fl2va`, `ref2va`) generating 24 fps video (`17n+5` frames, 5–15s, 32 px grid, guidance-distilled) + synchronized 32 kHz stereo audio. Selectable in both Video and Audio dropdowns; Local LLM Prompt Expansion automatically emits MiniMax-H3's structured sections (`integrated_multimodal_description` / `overall_soundscape` / `non_diegetic_music` for T2VA/I2VA/FL2VA/L2VA, or the 6-section `subject_definitions` / `retention_analysis` / `detailed_description` format for Ref2VA with `<Subject N>`/`<Picture N>`/`<Video N>`/`<Audio N>` and `(S1)` `<d>[Language] ...</d>` speech tags).\n\
• Lightricks LTX-2 / 2.3 / 2.5 & LTX-Video: Fast T2V/I2V on `8n+1` frames & 32 px grid (`LTX2Pipeline` / `LTXPipeline`). LTX-2.x synthesizes synchronized video + audio directly into MP4 and is selectable in both Video and Audio dropdowns; LTX-Video 2B runs fast on 8–12 GB GPUs.\n\
• Tencent HunyuanVideo-1.5 & HunyuanVideo: Cinematic 480p/720p T2V & I2V (`HunyuanVideo15Pipeline` with negative prompts; v1 `HunyuanVideoPipeline` with CFG + NF4, `4n+1` frames, VAE tiling).\n\
• CogVideoX / 1.5 (`2b`, `5b`, `5b-I2V`): Prompt-faithful 2B/5B T2V & I2V (`CogVideoXPipeline`, `4n+1` frames, 8/16 fps) running cleanly on 12–16 GB GPUs with offload + VAE tiling.",
            },
            KbSection {
                heading: "LoRA Adapters & Multi-LoRA Stacking",
                body: "• Search and download LoRAs from the dedicated **LORAS** section in the **Hugging Face** sidebar drawer (filtered with `Supported only` and quick pills for your installed models). Every LoRA displays whether its target base model is **Supported** or **Not supported** and lets you inspect and download individual `.safetensors` files.\n\
• Supported across all 17 Diffusers LoRA-capable adapters: `FLUX.3 Image Klein`, `FLUX.2-klein` (9B & 4B matched independently), `FLUX.2-dev`, `FLUX.1` / `Kontext`, `Ideogram 4.6`, `Qwen-Image` / `2.1`, `Qwen-Image-Edit`, `Z-Image`, `HiDream-I1`, `SDXL`, `SD 3.5`, `SD 1.5`, `Wan 2.2` (with High/Low-Noise expert targeting on A14B), `MiniMax-H3`, `LTX-2` / `LTX-Video`, `HunyuanVideo` (v1), and `CogVideoX`.\n\
• In **Simple Tuning**, select any installed compatible LoRA, stack multiple LoRAs via **+ Add LoRA** (e.g. a Lightning/distillation LoRA + a style LoRA), tune per-LoRA **Strength** (`0.0`–`2.0`), choose a specific `.safetensors` file when a repo contains multiple weights, and customize the editable **Trigger** word with its **Add / Off** toggle (**Add** preserves it unquoted during Prompt Expansion and prepends it at inference time without mutating your base prompt; **Off** keeps it as a note only).",
            },
            KbSection {
                heading: "Audio Models & Video Soundtracks",
                body: "• Video-to-Audio Foley: `MMAudio` (`hkchengrex/MMAudio`) and `HunyuanVideo-Foley` (`tencent/HunyuanVideo-Foley`) analyze the rendered video frames to synthesize frame-locked sound effects.\n\
• Text-to-Audio, SFX & Ambience: `Stable Audio Open 1.0 / Small`, `AudioLDM 2` / `MusicLDM` (`cvssp/audioldm2-large`), and `TangoFlux`.\n\
• Music & Speech: `MusicGen` (`facebook/musicgen-small/medium/large`, `stereo-*`, `melody` with Audio Reference conditioning), `Bark` (`suno/bark-small`, `suno/bark` with speaker presets), and native Apple Silicon **`MLX Audio`** (`mlx-community/Kokoro-82M-bf16`, `Qwen3-TTS-*`, `Dia-*`, `Chatterbox-*`, `F5-TTS-*`, `MiniMax-Music-*`).\n\
See the dedicated Audio Generation & Video Soundtracks article for workflow, merging, and tuning details.",
            },
        ],
        related: &[
            "loras",
            "audio",
            "diffusion",
            "local-llm",
            "hardware",
            "work-items",
        ],
    },
    KbArticle {
        id: "loras",
        category: "Models",
        title: "LoRA Adapters, Built-In LoRA Training & Troubleshooting",
        summary: "Training custom LoRAs directly in ligma (+ LoRA for FLUX.2-klein, FLUX.1, Z-Image, Qwen-Image, and SDXL), downloading/stacking HF LoRAs, and fixing black images or compatibility issues.",
        sections: &[
            KbSection {
                heading: "Built-In LoRA Training (`+ LoRA` Work Item)",
                body: "• Click **+ LoRA** in the Work Items header to train a custom `.safetensors` LoRA adapter directly inside your project across **FLUX.2-klein** (`base-9B` / `base-4B`, loads cleanly on fast 4-step `FLUX.2-klein-9b-kv`), **FLUX.1** (`dev` / `schnell` / `Kontext`), **Z-Image**, **Qwen-Image**, and **SDXL**.\n\
• **Generalized Presets**: Pick a **Training Goal** preset — **Character / Person**, **Art Style / Aesthetic**, **Object / Product**, **Clothing / Outfit**, **Concept / Lighting / Pose**, or **Custom** — to apply recommended rank, steps, learning rate, aspect bucketing, and optional **Face-Aware Crop** (OpenCV YuNet/Haar) without losing your trigger word.\n\
• **Dataset & Vision Auto-Captioning**: Drag-and-drop training images (including multi-select from `ASSETS`/`OUTPUTS` or OS files) or chain upstream `Image` work items (ideal for bootstrapping a synthetic multi-angle character sheet in one DAG!). When **Vision Auto-Caption** is enabled with a Vision LLM in System Config, Phase 0 automatically captions uncaptioned training images using preset-specific rules (e.g. Character omits immutable facial traits so identity binds cleanly to your trigger word; Style omits brushwork/medium words). Sibling `.txt` sidecar caption files are also picked up automatically.\n\
• **Memory-Efficient 3-Phase Training & Live Previews**: ligma caches VAE latents and text-encoder caption embeddings (Qwen3, CLIP+T5, Qwen2.5-VL, or dual-CLIP depending on architecture) to CPU first and unloads both encoders before loading the transformer/UNet (with Gradient Checkpointing and optional 4-bit NF4 QLoRA on CUDA). Enable **Validation Preview** to render periodic sample PNGs during training so you can visually check likeness and stop before overfitting.\n\
• **Using Trained LoRAs**: Trained `.safetensors` files embed standard Diffusers + `modelspec` + trigger metadata. Click **Use in New Image...** from the LoRA preview card or output context menu, select your project-trained LoRA directly from the **LORAS** dropdown on any compatible Image work item, or drag the `+ LoRA` work item onto a downstream Image work item to chain training → inference in one queue run.",
            },
            KbSection {
                heading: "Finding, Downloading & Stacking LoRAs",
                body: "• Open the **HF** sidebar drawer and switch to the **LoRAs** tab to browse and download LoRA/LoKr adapters from Hugging Face. Use **Supported only** and the quick base-model filter pills to narrow results, inspect individual `.safetensors` files before downloading, and manage cached adapters in **Downloaded LoRAs** (each row displays a **Supported** or **Not supported** badge plus whether its base model is installed).\n\
• In **Simple Tuning**, pick any installed compatible LoRA (matched by both model family and size variant — e.g. `FLUX.2-klein 9B` vs. `4B`, `Wan 2.2 5B` vs. `14B`, `SD 3.5 Medium` vs. `Large`). Click **+ Add LoRA** to stack multiple adapters, adjust each LoRA's **Strength** (`0.00`–`2.00`), pick a specific `.safetensors` **Weight File** for multi-file repos, or target `High-Noise` vs. `Low-Noise` on dual-transformer `Wan 2.2 A14B`.\n\
• **Trigger Words (`Add` / `Off`) & Secondary Concept Chips**: The primary **Trigger** text box is always editable (pre-filled from `README.md` / metadata when available, or type your own). The toggle beside it controls whether ligma automatically inserts that phrase for you:\n\
  - **Add (ON, default)**: Preserves the exact unquoted trigger phrase during Local LLM Prompt Expansion and automatically prepends it to the prompt sent to the model (even when Prompt Expansion is OFF) — skipped if it already appears in your prompt, and never mutating your saved base prompt.\n\
  - **Off**: Ignores the Trigger field during both Prompt Expansion and generation (keeping the text saved as a dimmed reference note) so you can type the trigger into your prompt yourself or leave it out.\n\
  - **Secondary Concept Triggers (`ligma.secondary_triggers`)**: Multi-concept LoRAs trained from Character Studio embed secondary accessory/clothing triggers right inside `.safetensors` metadata. Clickable chips appear under the LoRA row (**OFF** by default so you only activate an accessory when wanted), and any secondary trigger you toggle ON or type directly in your prompt is preserved verbatim during Local LLM Prompt Expansion.",
            },
            KbSection {
                heading: "Adding Custom / Local LoRAs (Not on Hugging Face)",
                body: "You can load custom `.safetensors` LoRAs (e.g. trained locally with `ai-toolkit`, Kohya, or SimpleTuner, or downloaded outside Hugging Face) in two ways:\n\
• **Option 1 — Full UI Discovery (Recommended, HF Cache Folder)**: Create a folder inside your Hugging Face hub cache (`$HF_HOME/hub`, defaulting to `~/.cache/huggingface/hub` on Linux/macOS or `%USERPROFILE%\\.cache\\huggingface\\hub` on Windows) following this layout:\n\
  `models--<namespace>--<name>/snapshots/local/your_lora.safetensors`\n\
  (For example: `models--local--my-klein-style/snapshots/local/my_style.safetensors`).\n\
  Click **Refresh** in the **HF → LoRAs** tab and ligma scans the `.safetensors` header (`ss_base_model_version` / `modelspec.architecture`) automatically.\n\
• **Explicit Compatibility & Trigger Metadata (`.ligma-lora-meta.json`)**: If a custom `.safetensors` file lacks architecture metadata or appears as **Not supported** / unknown base model, drop a small `.ligma-lora-meta.json` file alongside it in `snapshots/local/` (or add YAML frontmatter to `README.md` with `base_model:` and `instance_prompt:`):\n\
  `{\"base_model\": \"black-forest-labs/FLUX.2-klein-9B\", \"trigger_words\": [\"my_style\"]}`\n\
  Other common `base_model` values: `black-forest-labs/FLUX.2-klein-4B`, `black-forest-labs/FLUX.1-dev`, `stabilityai/stable-diffusion-xl-base-1.0`, `Wan-AI/Wan2.2-TI2V-5B-Diffusers`, `Qwen/Qwen-Image-Edit-2511`, `Tongyi-MAI/Z-Image-Turbo`. Once detected, the LoRA appears in **Downloaded LoRAs**, Simple Tuning dropdowns, and LAN server sync.\n\
• **Option 2 — Direct File Path (Advanced JSON Tuning)**: Switch a work item's Tuning view to **Advanced** and set `tuning.loras` directly to an absolute `.safetensors` file path or folder (e.g. `{\"repo_id\": \"/path/to/my_style.safetensors\", \"scale\": 0.8}`). Note that the path must exist on whichever machine runs inference (your LAN server when offloading).",
            },
            KbSection {
                heading: "Troubleshooting: Completely Black Images (NaN / Inf Overflow)",
                body: "A completely solid black PNG (`#000000`) with no Python error almost always means activations or latents overflowed to `NaN` or `Inf` during denoising or VAE decode (Diffusers casts `NaN` pixels to `0`). Check these causes in order:\n\
• **LoKr Adapters + CPU/Group Offload (`sequential_cpu` / `group_leaf`)**: PEFT `LoKr` layers store weights in `nn.ParameterDict` submodules whose `__getitem__` bypasses `Module.forward()`. Under `sequential_cpu` offload, `accelerate` left LoKr tensors on `meta` device — silently producing uninitialized CUDA memory / `NaN` (solid black images) — and crashed `group_leaf` with a CPU/CUDA device mismatch. ligma automatically bakes and unloads unquantized `LoKr`/ParameterDict adapters (`safe_fusing=True`) into plain linear weights before applying offload so all offload modes work identically. If you load a LoKr on a **quantized** model (`bnb_nf4` / `gguf`, where fusing is not possible), set **System Config → Offload Mode** to **Model CPU Offload** or **None**.\n\
• **Precision (`float16` vs. `bfloat16`)**: Verify **System Config → Precision (dtype)** is set to **`bfloat16`** (not `float16`) for `FLUX.2`, `FLUX.1`, `SD 3.5`, `Wan 2.2`, `Qwen-Image`, `Z-Image`, and `Ideogram 4.6`. `float16` overflows easily once LoRA deltas amplify attention activations.\n\
• **High Stacked Strengths or Distilled vs. Base Mismatch**: On 4-step distilled models (`FLUX.2-klein-9b-kv`, `FLUX.1-schnell`, `Z-Image-Turbo`), stacking multiple LoRAs both at `1.0` — or applying a LoRA trained for an undistilled base model (e.g. `FLUX.2-klein-base-9B`) — can push the large 4-step Euler jumps into `NaN`. Test each LoRA individually first, then dial stacked strengths down to `0.5`–`0.8` each.",
            },
            KbSection {
                heading: "Troubleshooting: Other Common LoRA Issues",
                body: "• **Stacking Standard LoRAs with BFL Fused-QKV LoKr Checkpoints**: Diffusers forbids loading a fused-QKV `LoKr` while an unfused-QKV `LoRA` is active (`to_q`/`to_k`/`to_v`). On unquantized pipelines, ligma automatically orders standard LoRAs first, bakes them into base weights at their exact scales, unloads PEFT wrappers, and then loads & bakes the LoKr cleanly on top — no manual reordering required.\n\
• **LoRA Missing from Simple Tuning Dropdown**: Open **HF → LoRAs → Downloaded LoRAs** and check its compatibility badge. Only **Supported** LoRAs matching both your work item's model family AND size variant (`9B` vs. `4B`, `5B` vs. `14B`) appear in Simple Tuning. If a custom LoRA shows as unknown/unsupported, add `.ligma-lora-meta.json` and click **Refresh**.\n\
• **Missing `peft` Dependency**: If loading a LoRA reports missing `peft`, open **Settings → Runtime Dependencies** and click **Install / Update Dependencies**.\n\
• **Trigger Word Not Appearing or Rendering as Literal Text**: Make sure the LoRA row's trigger toggle is set to **Add** (or type the phrase into your prompt yourself when set to **Off**) and leave trigger words **unquoted** — double quotes tell modern text-capable models (`FLUX.2`, `Ideogram 4.6`, `Qwen-Image`, `Z-Image`) to render the trigger phrase literally as text inside the image.",
            },
        ],
        related: &[
            "character-studio",
            "models",
            "system-config",
            "work-items",
            "local-llm",
            "hardware",
        ],
    },
    KbArticle {
        id: "character-studio",
        category: "Workflows",
        title: "Character Consistency & LoRA Dataset Studio (+ Character)",
        summary: "Turn a single generated character image into a consistent 8–64 photo LoRA training dataset using 2-stage anchors, automated face/yaw scoring, and 1-click + LoRA handoff.",
        sections: &[
            KbSection {
                heading: "Why 2-Stage Progressive Anchoring Works",
                body: "Training a character LoRA directly on 1–3 photos overfits the pose, lighting, and outfit. Conversely, generating 20 scenes directly from one front portrait often hallucinates inconsistent side-profile geometry.\n\
`+ Character` (`CHAR`) solves both problems in two stages:\n\
1. **Stage 1 · Canonical Anchors**: Generates 8 clean neutral studio views (*Front Neutral*, *3/4 Left*, *3/4 Right*, *Left Side Profile*, *Right Side Profile*, *Full-Body Front*, *Full-Body Left Profile*, and *Full-Body Right Profile*) — or an optional fast single-pass **2×2 Turnaround Sheet (Auto-Split)** — from your single Hero image. Inspect and click **Anchor** on your best views (MultiRef models automatically prioritize matching-scale and closest-angle anchors per shot, routing full-body side profiles into full-body Stage 2 shots and face anchors into portraits).\n\
2. **Stage 2 · Diverse LoRA Dataset**: Expands into a balanced 12-, 20-, 32-shot preset — or **Custom (`8–64` shots)** using on-the-fly procedural shot generation (curated slots 1–32 plus diverse non-repeating procedural slots 33–64) and optional chunked Local LLM rewriting — across framing scales, camera angles, expressions, lighting moods, environments, and varied wardrobes. Model-aware `CharacterModelProfile` tailoring automatically adapts reference phrasing, micro-detail optical cues, step/CFG defaults, reference resolution (1024 px), and negative prompts for undistilled base checkpoints (`FLUX.2-klein-base-9B`, `FLUX.3-base`, `Qwen-Image-Edit`) vs. distilled models (`FLUX.2-klein-9b-kv`, `FLUX.3` distilled, `Ideogram 4.6`).",
            },
            KbSection {
                heading: "Anti-Bleed Prompting, Signature Concept Tags, Theme Tailoring & Verification",
                body: "• **Analyze Hero (Vision LLM)**: Optional 1-click Vision pass separating *Immutable Identity Traits* (face geometry, hair, build) from *Removable Hero Traits* (hero shirt, original backdrop) so Stage 2 prompts explicitly change removable elements.\n\
• **Signature Accessories & Concept Tags (Secondary LoRA Triggers)**: Add secondary concept tags with disjoint rare trigger tokens (e.g. `zqv9k`, `vxk7r` — avoiding prefixes of your main character trigger) right beneath *Immutable Traits*. Each tag injects its **Visual Description** *only* into image generation prompts (and optionally attaches a dedicated reference photo, exported into `+ LoRA` by default via **Include Ref in LoRA** with a standalone product caption so the main character trigger never bleeds onto product shots) while front-loading *only* its anti-bleed **Caption Phrase** (`wearing zqv9k`) into LoRA training captions — automatically balancing tagged shots, dedicated **`AccessoryDetail`** (`Detail`) close-ups, and untagged contrast shots with a live readiness counter (`S1 · S2 · Detail · Ref · Contrast`).\n\
• **Model Generation Tuning**: Expand the collapsible **Model Generation Tuning** card to inspect or override per-character Steps, Guidance Scale, Max Ref Dim (`768`/`1024`/`1536 px`), and Negative Prompt (active on undistilled CFG checkpoints with 1-click model defaults).\n\
• **Scene Theme & `Rewrite All Shots (LLM)...`**: Enter any custom genre or world (e.g. `1920s noir detective`, `cyberpunk courier`) and click **Rewrite All Shots (LLM)...** to confirm and generate a brand-new, concept-aware Stage 2 shot distribution from scratch (boosting Full-Body coverage and adding dedicated `Detail` shots when accessories are present, optionally clearing old Stage 2 candidate links while preserving Stage 1 anchors). Expand any shot card to edit its `Title`, `Prompt Body`, `Outfit Hint`, or `Caption Tmpl` inline.\n\
• **Reuse Existing Outputs / Assets (`+ Attach` or Drag-and-Drop)**: Drag and drop any existing project Output, Asset, or OS image file directly onto any Stage 1 or Stage 2 shot card — or click **`+ Attach`** to browse, search, preview, and attach images from another iteration without regenerating. Reused images are automatically selected and curation-locked so Best-of-K preserves them.\n\
• **Keep Signature Outfit & IP-Adapter FaceID**: Leave **Keep Signature Outfit** **OFF** for photorealistic LoRAs so outfits vary; turn **ON** for costumed characters. When using `SDXL` or non-Kontext `FLUX.1-dev`, enable the built-in **IP-Adapter FaceID** toggle (`scale 0.55–0.75`) so poses stay free while identity locks.\n\
• **Best-of-K, Automated Scoring & Small-Face Polish**: Set `Candidates / Shot (K)` to `2–4` to sample multiple seeds per shot. When a batch finishes (or when you click **Score Consistency**), ligma runs fast CPU **OpenCV YuNet + SFace ONNX** (~30 ms/image) — or optional 512-D **InsightFace ArcFace ONNX** (`w600k_r50.onnx` via `onnxruntime`) — to compute face similarity, head yaw (`Front` / `3/4` / `Profile`), face resolution, sharpness, and perceptual dHash deduplication, falling back seamlessly to **Vision LLM** for stylized/anime/non-human characters. Click **Polish Small Faces** to restore soft (<140 px) faces on full-body shots via CodeFormer/GFPGAN before training.",
            },
            KbSection {
                heading: "1-Click Handoff to + LoRA & Long-Term Reuse",
                body: "1. Start from any generated Output or imported Asset via right-click → **Build Character Dataset...** (or click **+ Character** in Work Items).\n\
2. Review the **WORKFLOW & COVERAGE** card (aim for 12–25 kept images spanning Front, 3/4, Profile, and Full-Body) and **Re-roll** any weak shot in 1 click.\n\
3. Click **Create / Update LoRA Trainer ->** to build a linked `+ LoRA` (`Character` preset) item pre-loaded with Hero + approved shots + concept reference photos, front-loaded anti-bleed captions, secondary concept triggers (`ligma.secondary_triggers`), automatically tuned multi-concept defaults (`1024 px`, `rank = 32`, `alpha = 32`, `~40` passes/image min `1200` steps, full-body sample prompt when `FullBody` concepts are present), and your matching cached trainable base checkpoint (**FLUX.2-klein**, **FLUX.1**, **Z-Image**, **Qwen-Image**, or **SDXL**). All 5 trainers use sample-weighted aspect-ratio bucketing so wide/tall full-body images are never over-sampled.\n\
4. Once trained, right-click the `.safetensors` output → **Use LoRA in New Image...** to reuse your character reliably across any future scene. (You can also select multiple images or a folder in Outputs/Assets and right-click → **Train LoRA from Selected...**, or right-click **Outputs** or any Outputs folder → **Delete Unlinked Outputs...** to bulk-delete rejected candidates and unused renders while keeping every output tied to a work item.)",
            },
        ],
        related: &["story-studio", "loras", "models", "local-llm", "work-items"],
    },
    KbArticle {
        id: "story-studio",
        category: "Workflows",
        title: "Story Director (+ Story -> Character Dataset)",
        summary: "Turn multi-paragraph story prose (setting, genre, character traits, environments, outfits, and emotional tone) into a tailored 1:1 Character Consistency Studio work item via Local LLM.",
        sections: &[
            KbSection {
                heading: "From Multi-Paragraph Prose to a Complete Character Dataset",
                body: "Click **+ Story** (`STORY`) in Work Items to author a rich multi-paragraph brief describing your character's setting, genre, traits, recurring environments, wardrobe, lighting, and emotional moments (or click **Import .txt/.md...** to load an existing text file).\n\
When you click **Generate Character from Story (LLM)**, ligma runs a two-pass structured pipeline inside a single `llama-server` boot (local or offloaded over LAN via `POST /api/v1/story-character`):\n\
1. **Pass 1 · Story Bible Extraction**: Extracts character identity metadata (`character_name`, trigger word, class token), visual domain, outfit variation policy, explicitly stated physical traits (never inventing conflicting traits when omitted), genre-weighted expressions (e.g. horror -> surprise, fear, anger; wedding -> joy, laughter; corporate -> focused office composure), environments, outfits, lighting moods, and a clean neutral **Hero Portrait Prompt**.\n\
2. **Pass 2 · Angle-Preserving Shot Synthesis**: Synthesizes all 12, 20, 32, or **Custom (`8–64`)** Stage 2 shots in chunks of 8 while strictly preserving framing scales, 3D yaw coverage (`front`, `3/4 L/R`, `Profile L/R`), aspect ratios, and anti-bleed `{trigger}`/`{outfit}` captions — paired with all 8 canonical Stage 1 studio anchors (front, 3/4 left & right, left & right profiles, full-body front & left/right profiles) and any extracted recurring signature concept tags.",
            },
            KbSection {
                heading: "Deterministic Gap Fallbacks & Editable Hero Portrait Prompt",
                body: "• **Automatic Gap Fallbacks**: If your story omits certain details (such as outfits, physical traits, or secondary locations), or if the LLM omits a shot slot, ligma fills only the missing pieces from canonical studio defaults and reports exact fallback diagnostics inside the Story Studio card.\n\
• **Editable Hero Portrait Prompt**: You can attach an existing Hero image directly to the Story item (carried forward into the generated Character item), **or** inspect and freely edit the drafted **Hero Portrait Prompt** and click **+ Create Hero Image ->** to spawn a separate editable `+ Image` work item (automatically chained into the linked Character if no Hero reference is attached yet).\n\
• **1:1 Linked Updates**: Revising your story prose and clicking **Update Linked Character (LLM)** refreshes the linked Character's Stage 2 shots in place while preserving Stage 1 anchors, existing generated candidates, and manual curation locks.",
            },
        ],
        related: &["character-studio", "local-llm", "loras", "work-items"],
    },
    KbArticle {
        id: "audio",
        category: "Models",
        title: "Audio Generation & Video Soundtracks",
        summary: "Standalone Audio (`+ Audio`) work items and post-video soundtracks, Foley, music, or speech with automatic duration inference and FFmpeg muxing.",
        sections: &[
            KbSection {
                heading: "Standalone Audio Work Items (`+ Audio`)",
                body: "Click **+ Audio** in the Work Items header to create an independent Audio (`AUD`) work item that outputs a `.wav` file directly — supporting `AudioLDM 2` / `MusicLDM`, `Stable Audio Open 1.0 / Small`, `MusicGen`, `MMAudio`, `HunyuanVideo-Foley`, `TangoFlux`, `Suno Bark`, and Apple Silicon **`MLX Audio`** (`Kokoro`, `Qwen3-TTS`, `Dia`, `Chatterbox`, `F5-TTS`, `MiniMax Music`).\n\
Simple Tuning exposes standalone parameters relevant to your chosen audio model: **Duration (s)** (clamped to the model's supported length), **Seed**, **Steps**, **Guidance Scale**, **Temperature**, **Top-K**, **Voice Preset**, and optional **Audio Reference** or **Video Clip** inputs. Generated `.wav` files preview directly in the Preview pane and wait paused until you click **Play** (no autoplay).",
            },
            KbSection {
                heading: "Collapsible Audio Section in Video Work Items",
                body: "Every Video (`VID`) work item includes a collapsible `Audio` section directly below `References` and above `Output`. Flip its inline toggle ON to expand its full authoring tree: `Prompt`, `Negative Prompt` (shown for CFG-capable models), `Prompt Expansion`, `Expanded Prompt`, `Expanded Negative Prompt`, `Tuning` (Simple / Advanced JSON), and `References` (optional `.wav`/`.mp3`/`.flac`/`.ogg` conditioning clips for melody or style).",
            },
            KbSection {
                heading: "Automatic Video Inference & Post-Video Execution",
                body: "Dedicated audio models run automatically **after** the video finishes rendering — ligma releases the video pipeline first to free 100% of VRAM, probes the rendered MP4 for its exact duration and framerate (via `ffprobe`, PyAV, or `ffmpeg`), and passes those values (plus the rendered video itself for V2A Foley models like `MMAudio` and `HunyuanVideo-Foley`) directly to the audio adapter.\n\
Because duration, FPS, and resolution are inferred automatically from the video, Simple Audio Tuning hides those redundant fields and shows a read-only summary instead.",
            },
            KbSection {
                heading: "Built-In Video Audio, Multi-Function Models & Replace / Mix Merging",
                body: "• Multi-function models like `MiniMaxAI/MiniMax-H3` and `LTX-2 / 2.3 / 2.5` synthesize joint video + audio natively when `Audio` is OFF (`built-in (MiniMax-H3)` / `built-in (LTX-2)` badge), AND also appear in the **Audio** dropdown on *any* Video work item (for example, using `MiniMax-H3` `ref2va` to extract a 32 kHz stereo soundtrack conditioned on a rendered `Wan 2.2` clip).\n\
• When `Audio` is ON, ligma merges the synthesized WAV into the final MP4 via FFmpeg:\n\
  - **Replace**: replaces any existing audio stream with the generated track.\n\
  - **Mix**: blends the generated track with the video's original soundtrack (`amix`), honoring your **Track Gain (dB)** offset (`-12 dB` to `+6 dB`).",
            },
            KbSection {
                heading: "Audio Prompt Expansion with Video Context",
                body: "Enabling `Prompt Expansion` inside the `Audio` section instructs the local `llama-server` LLM using model-specific audio rules AND injects the parent video's prompt and duration as context — generating duration-fitted speech for `Bark`, instrumental scores for `MusicGen`/`MusicLDM`, or frame-synced Foley cues for `MMAudio`/`HunyuanVideo-Foley`.",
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
                heading: "Latent Space, Output Sizes & VAE",
                body: "Diffusion models operate in a compressed latent space via a Variational Autoencoder (VAE, 8x–16x smaller per side than RGB pixels). After denoising completes, the VAE decodes latents back into pixels. Because VAE decode allocates large temporary feature maps, enabling VAE Tiling and VAE Slicing prevents out-of-memory crashes at the final step.\n\
• Every spatial image and video model exposes **Small**, **Medium**, **Large**, and **XL** grid-aligned Output Size presets across all 5 aspect ratios (`16:9`, `4:3`, `1:1`, `3:4`, `9:16`).\n\
• Models whose native resolution ceiling exceeds `XL` also expose a **Max** preset (up to 4 MP on `FLUX.2-klein` / `FLUX.2-dev` / `Qwen-Image` / `Z-Image`, true 4K long-edge up to `4096×4096` on `FLUX.3 Image Klein` and `Ideogram 4.6`, and 1080p/2K on `MiniMax-H3` and `LTX-2.x`). Keep VAE Tiling & Slicing enabled when running `XL` or `Max`.",
            },
            KbSection {
                heading: "Steps & Distilled vs. Base Models",
                body: "Generation starts from deterministic Gaussian noise (set by your Seed) and iteratively predicts velocity/noise to reach the image or video described by your prompt.\n\
• Distilled models (`FLUX.3 Image Klein`, `FLUX.2-klein`, `FLUX.1-schnell`, `Z-Image-Turbo`, `SD 3.5 Large-Turbo`, `SDXL-Turbo`, `Ideogram` TurboTime LoRA, `Stable Audio Open Small`) bake the trajectory into 4–16 steps — raising steps too high wastes time and can over-sharpen or degrade outputs.\n\
• Base image/video models (`FLUX.3 Image Klein Base`, `FLUX.1-dev`, `FLUX.2-dev`, `SDXL`, `SD 3.5`, `Qwen-Image`, `HiDream-I1`, `Wan 2.2`, `MiniMax-H3`, `LTX-2`, `HunyuanVideo`, `CogVideoX`) typically need 20–50 steps.",
            },
            KbSection {
                heading: "CFG, True CFG & Negative Prompts",
                body: "Classifier-Free Guidance (CFG) runs conditional and unconditional passes per step and amplifies the difference by `guidance_scale`.\n\
• Guidance-distilled models (`FLUX.3 Image Klein` distilled, `FLUX.2-klein`, `FLUX.1-schnell`, `Z-Image-Turbo`, `MiniMax-H3`) do NOT use CFG or negative prompts.\n\
• `Qwen-Image-Edit` and `Qwen-Image-2512` use `true_cfg_scale` (~4.0 + a negative prompt); `Qwen-Image-2.1` omits CFG/negative prompts.\n\
• `HunyuanVideo-1.5` uses negative prompts natively (no CFG slider), while `Wan 2.2 I2V-A14B` exposes dual high/low-noise CFG (`guidance_scale` + `guidance_scale_2`).",
            },
            KbSection {
                heading: "Flow Shift & Schedulers",
                body: "Rectified flow models (`Wan 2.2`, `SD 3.5`) expose `flow_shift` to bias denoising budget toward early global composition/motion (higher shift like 5.0 for 720p/14B video; 3.0–3.5 for 480p/5B video or SD 3.5). `SDXL` / `SD 1.5` / `Wan 2.2` also expose scheduler selection (`UniPC`, `DPM++ 2M Karras`, `Euler Ancestral`, `FlowMatch Euler`).",
            },
        ],
        related: &["models", "system-config", "work-items"],
    },
    KbArticle {
        id: "local-llm",
        category: "Concepts",
        title: "Local LLMs, Vision I2T & Prompt Expansion",
        summary: "How llama-server runs GGUF text and Vision-Language models (Qwen3 / Qwen2.5-VL), expands prompts, and frees VRAM.",
        sections: &[
            KbSection {
                heading: "How Local LLM Inference Works",
                body: "`llama.cpp` (`llama-server`) runs quantized GGUF large language models locally over a loopback-only OpenAI-compatible HTTP API (`127.0.0.1:<free_port>`). Models are compressed to 4–8 bits per weight (GGUF) so `Qwen/Qwen3-8B-GGUF` (~5 GB) fits effortlessly in 12 GB VRAM and larger checkpoints like `Qwen/Qwen3-32B-GGUF` split cleanly across VRAM + system RAM.",
            },
            KbSection {
                heading: "GGUF Quants & GPU Layers (-ngl)",
                body: "• `Q4_K_M` / `UD-Q4_K_M`: Best balance of quality and memory footprint.\n\
• `Q6_K` / `Q8_0`: Near-lossless quality when memory allows.\n\
• `GPU Layers (-ngl)`: Defaults to **`auto`** (lets `llama-server` fit as many layers as possible into VRAM and keep the rest in system RAM). Switch to `all` when a model fits completely in VRAM, `24` for manual partial split, or `0` for CPU-only.",
            },
            KbSection {
                heading: "Encoder-Aligned Prompt Expansion, Vision I2T & GPU Mutual Exclusion",
                body: "ligma uses distilled, model-specific prompting contracts (and `response_format` JSON Schema grammar for Ideogram 4.6 T2I/Edit JSON and `{prompt, negative_prompt}` outputs) across two Local LLM scopes in System Config:\n\
• **Prompt Expansion LLM**: Toggle per-work-item (or Audio sub-item) `Prompt Expansion` beneath `Prompt` / `Negative Prompt` — `Expanded Prompt` and `Expanded Negative Prompt` collapse neatly underneath the toggle and stay disabled whenever Local LLM is not configured — or click **Expand Now** in the editor to review the result before queuing. Short stubs (<15 words) expand richly, detailed prompts (>=40 words) are refined conservatively while preserving double-quoted signage verbatim, and unchanged prompts skip re-expansion via content hashing.\n\
• **Vision LLM (Image-to-Text References)**: Configure a Vision-Language GGUF repo such as `Qwen/Qwen2.5-VL-7B-Instruct-GGUF` (companion `*mmproj*.gguf` is auto-detected recursively in your HF cache) to click **Generate** in any Reference Description editor — or enable `Auto-Generate on Queue` to caption references automatically in Phase 0.\n\
• **Strict GPU Mutual Exclusion**: Only one GPU-intensive task (Queue Run, Vision I2T Generate, or Expand Now) runs at a time, and `llama-server` shuts down cleanly between phases so 100% of VRAM is freed for diffusion.",
            },
        ],
        related: &["system-config", "models", "loras", "dependencies"],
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
                    "• Device (`Auto`, `CUDA`, `MPS`, `MLX`, `CPU`): Auto picks CUDA on Linux/Windows NVIDIA, ROCm on Linux AMD, MPS on Apple Silicon, and automatically routes `mlx-community/*` / `mflux-community/*` repos to native MLX on macOS.\n",
                    "• Precision (`bfloat16`, `float16`, `float32`):\n",
                    "  - `bfloat16` (Recommended on RTX 30xx/40xx/50xx & M2+): Same wide dynamic range as FP32 (prevents NaN black frames) at half the memory.\n",
                    "  - `float16`: Best for older GPUs without native BF16 (RTX 20xx Turing, Apple M1).\n",
                    "  - `float32`: Double the VRAM, much slower — rarely needed except internally for Wan's VAE (handled automatically).",
                ),
            },
            KbSection {
                heading: "VRAM Offload & Quantization",
                body: "• Sequential CPU Offload: Streams individual layers on demand. Fits almost any model into 12 GB VRAM, slowest speed.\n\
• Group Leaf Offload: Asynchronously streams leaf groups from pinned RAM. Much faster than sequential offload on 12 GB GPUs with 48–64 GB host RAM (keep `group_offload_use_stream: false` on 12 GB).\n\
• Model CPU Offload: Swaps whole components (Text Encoder <-> Transformer <-> VAE). Ideal for 16–24 GB GPUs or 4-bit NF4 on 12 GB.\n\
• Staged Unload (Unified Memory): Stages inactive components off Apple Silicon Metal between encoding, denoising, and VAE decode (recommended on macOS unified memory).\n\
• None (Full GPU): Entire pipeline stays in VRAM (needs 24–48+ GB).\n\
• Quantization (`None`, `4-bit NF4`, `4-bit MLX`, `8-bit MLX`, `GGUF`): Shrinks weights so large transformers fit in less VRAM (`4-bit NF4` is CUDA-only; use `4-bit MLX` / `8-bit MLX` on Apple Silicon).\n\
• MLX Wired / Cache Limit (GB): Optional macOS Metal memory limits clamped to Apple Silicon's safe working-set budget.",
            },
            KbSection {
                heading: "Memory & Workflow Toggles",
                body: "• VAE Tiling / VAE Slicing: Splits final image/video decode into chunks to eliminate end-of-generation OOM spikes.\n\
• Reuse Pipeline: Keeps the loaded model resident across consecutive queued items using the same checkpoint.\n\
• Skip Existing Outputs: Resumes a multi-item batch without regenerating finished clips/frames (automatically re-queues if prompts, tuning, Vision LLM, or Local LLM expansion state change).\n\
• Per-Item Max Ref Dim: Configured per work item in Tuning (Small 512px / Medium 768px / Large 1024px / XL 1536px) for reference-capable image models.",
            },
        ],
        related: &["hardware", "work-items", "local-llm"],
    },
    KbArticle {
        id: "work-items",
        category: "Reference",
        title: "Work Items, Tuning & Chaining",
        summary: "Organizing multi-stage image/video/audio workflows, chaining outputs into downstream inputs, and reading failure reports.",
        sections: &[
            KbSection {
                heading: "Work Item Types & Chaining (DAG)",
                body: "Projects hold any number of Image (`IMG`), Video (`VID`, including standalone Video Post-Process `POST`), Audio (`AUD`), Concat (`CAT`), LoRA Trainer (`LORA`), Character Consistency Studio (`CHAR`), and Story Director (`STORY`) work items. You can attach project files from `assets/` OR chain an upstream work item's output directly into a downstream item:\n\
• **Reference**: Character, wardrobe, style, or multi-reference conditioning (`FLUX.3 Image Klein`, `FLUX.2`, `FLUX.1-Kontext`, `Ideogram 4.6`, `Qwen-Image-Edit`, `Qwen-Image-2.1`, `Z-Image`, `SDXL`/`SD 3.5`/`SD 1.5`, `MiniMax-H3 ref2va`).\n\
• **First Frame / Last Frame**: Start and optional end keyframes for `Wan 2.2`, `MiniMax-H3 fl2va`, `LTX-2`/`LTX-Video`, `HunyuanVideo`, and `CogVideoX`. Chaining an upstream `.mp4` into a downstream video's First Frame automatically extracts the final RGB frame for seamless multi-clip continuity.\n\
• **Video Clip**: Ordered video segments fed into a lossless FFmpeg Concat step (reorderable with `^` / `v` buttons in Tuning), or attached to a standalone V2A Foley Audio item.\n\
• **Audio Reference**: Optional `.wav`/`.mp3`/`.flac`/`.ogg` conditioning clips for standalone Audio items or a Video item's `Audio` section.\n\
When you run the queue, ligma sorts dependencies topologically, catches missing inputs/cycles up front, and supports one-click **Retry Failed** if any item errors.",
            },
            KbSection {
                heading: "Editing, Immutable Queuing, Batch Outputs & Restore",
                body: "• All prompt, reference description, Audio prompt, Simple Tuning, and Simple System Config edits autosave automatically; press `Ctrl+S` / `Cmd+S` anytime to save immediately.\n\
• Click **`+`** on any work item row (or **Right-click → Add to Queue**) to append an **immutable snapshot** to the Working Queue. Editing the work item afterwards never changes already-queued entries, so you can modify and queue multiple variations from a single work item and remove individual entries with **`-`** in the Working Queue. Every item keeps its individual row across three cleanly separated sections — **`IN PROGRESS`** (active item at the top), **`QUEUED`** (submitted items waiting their turn, cleanly separated from staged **Next Batch** items), and **`COMPLETED`** (finished items moving to the bottom with click-to-preview and mid-run **Clear Done**) — both locally and on LAN servers. Control whether items added mid-run wait for the next **Run Queue** (**Batching (Default)**, best for pipeline reuse) or auto-start/stream immediately (**Continuous**, pipelines are not reused across run boundaries) in **Settings → Queue Behavior**.\n\
• Setting `Num Images > 1` on supported image models saves every generated variation (`<stem>.png`, `<stem>_b2.png`, ...) and records all of them in `Outputs` history.\n\
• **Queue Output Folder Selector**: Before clicking **Run Queue** (even after staging 100+ items), use the folder selector button next to **Run Queue** to pick `Outputs (Root)`, any root-level folder in `OUTPUTS`, or **`+ New Folder...`** to create a new root folder on the fly. All outputs generated by that batch are placed directly inside the selected folder (and each launched batch freezes its own destination folder cleanly across local runs, pipelined LAN batches, and app-restart re-attach).\n\
• Right-click any Image, Video, or Audio work item and choose **Generate Variations...** to queue 1–100 immutable random-seed variations without adding duplicate items to the project. Variations respect **Settings → Queue Behavior**: in **Batching (Default)** mode they are added to the Working Queue (each individually removable with **`-`**) until you click **Run Queue**, while in **Continuous** mode they queue and start/stream automatically. All variation snapshots and their input files are frozen immediately at submission (and bundled together on LAN servers) so you can edit or even delete the parent work item mid-run while every variation finishes cleanly and streams back into `Outputs` with clean `{Name} · seed {seed}` display names and full provenance for one-click **Restore** (never compounding `(seed ...)` suffixes across repeated restores or copies). Local LLM prompt expansion and Vision I2T run once per batch so only the seed varies.\n\
• **Organizing `ASSETS` & `OUTPUTS` with Virtual Folders, Multi-Select, Editable Names & Reordering**: Both `ASSETS` and `OUTPUTS` support arbitrary recursive virtual folders saved in `project.json` (and preserved across `.ligma-bundle` export/import) without breaking any disk paths or references. Click **`+ Folder`** in either section header (or **Right-click → New Folder / New Subfolder**) to create a folder and name it inline immediately. Use **`Cmd/Ctrl+Click`** to toggle items, **`Shift+Click`** for range selection, or **`Cmd/Ctrl+A`** to select all visible items in the focused section (`Esc` clears selection): multi-selected items drag together into folders or onto Work Items, show an inline **`Move to...` / `Delete` / `Clear`** bar and multi-selection right-click menu (**New Folder with Selection**, **Move Selected to Root**, **Delete N Selected...**), and support bulk delete (with a confirmation dialog) via the action bar or **`Delete`/`Backspace`**. Double-click, press `F2`, or right-click any asset, output, or folder to edit its display name freely (used automatically as the default filename when exporting). Drag items or folders within `ASSETS` or `OUTPUTS` to reorder or drop into/out of folders (blue drop lines show before/after placement, highlighted folder rows drop inside, and dropping onto the section header moves items back to root), or press **`Shift+Up` / `Shift+Down`** for keyboard reordering. Dragging an asset or output onto a Work Item continues to attach it as an input. Deleting an empty folder removes it immediately; deleting a non-empty folder lets you choose between **Delete Folder Only (Keep Items)** or **Delete Folder & Contents**.\n\
• Choose a cached checkpoint from the **Model** dropdown at the top of each work item (and Video `Audio` sub-item) first — **Tuning** unlocks once a model is selected and stays locked to that model. Switching models resets all tuning parameters to the new model's defaults (with a confirmation warning that can be toggled in **Settings → Confirm Model Change**) and invalidates stale expanded prompts.\n\
• Click any Output row's inline **Restore** button (or right-click): standalone outputs restore immediately in one click, while chained outputs prompt for **Restore Entire Chain** vs **Restore Single Work Item** (configurable default in Settings). Every attached static reference (asset or output) and every generated output automatically stores deduplicated SHA-256 copies in `.provenance/`, so deleting files from `ASSETS` or `OUTPUTS`—or deleting an already-generated upstream work item—preserves downstream references automatically (while deleting an ungenerated upstream work item still prompts before removing connected dependents). Removing references, work items, queued entries, or outputs automatically garbage-collects unreferenced `.provenance/` backups.",
            },
            KbSection {
                heading: "Preview Zoom/Pan, Native Video/Audio Player & Suggested Models",
                body: "• **Preview Zoom & Pan**: Scroll the mouse wheel or use `-` / slider / `+` / `Reset` (`100%`–`600%`). When zoomed in, left-click drag pans; at `100%` fit view, dragging links the preview into work items.\n\
• **Native MP4 Video & Audio Previews**: Play `.mp4`/`.mov` videos and `.wav`/`.mp3`/`.flac`/`.ogg`/`.m4a` audio directly in-app (AVFoundation on macOS, Media Foundation on Windows, GStreamer on Linux) with Play/Pause, timeline scrub, Loop, Mute, and Volume — plus automatic recovery, **Retry Preview**, and **Open in System Player** fallback if a codec is unavailable. Standalone audio previews never autoplay; click **Play** to start.\n\
• **Hugging Face Manager**: Sign in via 1-click **Sign in with Hugging Face** OAuth 2.0 (PKCE) in your browser (with a collapsible **Or paste token** fallback), search Hub models or paste an exact `org/repo` / Hugging Face URL (**Supported only** by default), or browse hardware-tiered ungated **Suggested Models**. Click any model card to expand the inline **Variant Inspector** before downloading—showing exact file sizes, multi-shard GGUF totals, bit-depth filter pills (`1b`–`16b`), hardware fit badges (**VRAM** / **GPU+RAM** / **Too large**), a **★ Recommended** pick for your GPU/RAM, an optional **Include Vision mmproj** projector toggle, and Diffusers precision/format profiles (skipping redundant `.ckpt`/`.bin`/Flax/ONNX duplicates). In **Downloaded Models**, expand multi-quant GGUF repos to inspect per-variant disk usage, add another quantization (**+ Add variant**), or delete individual quantizations without removing the entire repo.",
            },
        ],
        related: &[
            "models",
            "loras",
            "character-studio",
            "story-studio",
            "post-process",
            "audio",
            "diffusion",
            "system-config",
            "shortcuts",
        ],
    },
    KbArticle {
        id: "shortcuts",
        category: "Reference",
        title: "Keyboard Shortcuts & Mouse Gestures",
        summary: "Quick reference for every keyboard shortcut, drag-and-drop workflow, and mouse gesture in ligma.",
        sections: &[
            KbSection {
                heading: "Global Keyboard Shortcuts",
                body: "• `Ctrl+S` / `Cmd+S`: Save the active project (`project.json`, prompt file, or active Settings form) immediately.\n\
• `Up` / `Down` / `Left` / `Right` / `Home` / `End`: Navigate the Workspace tree (`System Config`, `WORK ITEMS`, work items & sub-items, `PROMPTS`, `ASSETS`, `OUTPUTS`, and virtual folders) when the tree is focused (or no text input is focused). `Up`/`Down` move across visible rows without auto-expanding collapsed items, `Right` expands a folder/section/work item or steps into the first child, `Left` collapses or jumps to the parent, and stepping across work items, `ASSETS`, or `OUTPUTS` updates the Preview pane (respecting the global Preview On/Off toggle).\n\
• `Shift+Up` / `Shift+Down`: Reorder the focused asset, output, or virtual folder up or down among its siblings in `ASSETS` or `OUTPUTS`.\n\
• `Cmd/Ctrl+Click` / `Shift+Click` / `Cmd/Ctrl+A`: Toggle, range-select, or select all visible items in `ASSETS` or `OUTPUTS` for multi-drag, folder organization, or bulk deletion.\n\
• `Delete` / `Backspace`: Delete the selected work item(s), asset(s), output(s), or folder(s) (gated behind a confirmation dialog).\n\
• `F2`: Begin inline renaming the focused work item, asset, output, or virtual folder.\n\
• `Escape`: Dismisses the topmost visible overlay in strict visual order (Notice -> Confirmation Modal -> Preflight -> Welcome Tour -> Context Menu -> Dropdown -> Inline Rename -> Open Sidebar Drawer).\n\
• `Enter`: Commits an active inline work-item, asset, output, or folder rename (or inserts a newline inside multi-line prompt/JSON editors). Clicking outside an inline rename box or pressing `Up`/`Down` cancels the rename immediately without saving.",
            },
            KbSection {
                heading: "Mouse, Drag-and-Drop & Preview Gestures",
                body: "• **Double-click**, press **`F2`**, or **Right-click → Rename** any work item, asset, output, or virtual folder in the project tree (or the Preview header) to edit its display name inline (`Enter` or **OK** saves; clicking away, `Up`/`Down`, or `Escape` cancels without saving).\n\
• **Right-click** work items, assets, outputs, virtual folders, `ASSETS`/`OUTPUTS` headers, the Preview pane, or cached Hugging Face models & LoRAs for contextual actions (New Folder, New Subfolder, Move Up/Down, Move to Root, Expand/Collapse All Folders, Run Item, Generate Variations, Duplicate, Export, Restore, Show in File Browser, Inspect Variants & Sizes, Show in Web Browser, Delete).\n\
• **Drag within `ASSETS` or `OUTPUTS`** to reorder items and folders (blue top/bottom drop line) or nest them inside any folder (highlighted folder row) or back to root (section header) — while still dragging any asset or output onto a work item to attach it as an input.\n\
• **Drag from OS File Manager** onto `ASSETS`, any Assets virtual folder, any work item, or the Tuning `INPUTS` card to copy reference images/videos/audio directly into `assets/` (and place them into the dropped folder).\n\
• **Drag from Preview (at 100% zoom), `OUTPUTS`, or `ASSETS`** onto any work item to attach it as an input (auto-selecting `First Frame`, `Last Frame`, `Reference`, or `Video Clip`).\n\
• **Scroll Wheel** over an image/video preview zooms smoothly (`100%`–`600%`); **Left-drag** while zoomed pans around the frame.",
            },
        ],
        related: &["overview", "work-items"],
    },
    KbArticle {
        id: "dependencies",
        category: "Architecture",
        title: "Dependencies & Libraries Explained",
        summary: "Every tool and Python library ligma uses, how one-click Setup & Updates work, and fixing 'No module named torch'.",
        sections: &[
            KbSection {
                heading: "Fixing 'No module named torch'",
                body: "This error means ligma's isolated Python virtual environment (`.venv/` in a git checkout, or OS app-data `.venv` in packaged builds) hasn't been created or populated with PyTorch yet.\n\
Fix: Open **Settings -> Runtime Dependencies** (top-left gear icon) and click **Install Required Dependencies** (or **Check** / **Update** anytime to pull the latest compatible `diffusers`, `transformers`, `mmaudio`, `hunyuanvideo_foley`, and `tangoflux`).",
            },
            KbSection {
                heading: "How the Stack Fits Together",
                body: "• **Rust + Rune**: Renders the 60 FPS GPU interface, manages config/projects, runs hardware preflight checks, serves the LAN HTTP API, and supervises subprocesses so nothing is orphaned if ligma closes.\n\
• **PyTorch (`torch`, `torchaudio`)**: Executes GPU tensor math over CUDA (Linux & Windows NVIDIA), ROCm (Linux AMD), or MPS (Apple Silicon).\n\
• **Diffusers (`diffusers` git main) & PEFT (`peft`)**: Image, video, and audio pipelines (`FLUX.3 Image Klein`, `FLUX.2`, `FLUX.1`, `Ideogram 4.6`, `Qwen-Image/Edit`, `Z-Image`, `SDXL`, `SD 3.5`, `SD 1.5`, `HiDream-I1`, `Wan 2.2`, `MiniMax-H3`, `LTX-2`/`LTX-Video`, `HunyuanVideo`, `CogVideoX`, `Stable Audio`, `AudioLDM 2`) plus LoRA adapters.\n\
• **Transformers (`transformers`) & Accelerate (`accelerate`)**: Language/vision encoders (`Qwen3`, `Qwen3-VL`, `Qwen2.5-VL`, `UMT5-XXL`, `Llama-3.1`), `MusicGen`/`Bark` audio models, and CPU/GPU memory offloading.\n\
• **Quantization (`bitsandbytes`, `gguf`)**: 4-bit NF4 (CUDA) and K-quant weight loading for 12–16 GB VRAM.\n\
• **Apple Silicon MLX (`mlx`, `mflux`, `mlx-audio`, `mlx-video-with-audio`)**: Native macOS acceleration for `FLUX.3`, `FLUX.2-klein`, `FLUX.1`, `Qwen-Image/Edit`, `Z-Image`, `SeedVR2`, `LTX-2`, `Wan 2.x`, and `MLX Audio` with 4/8-bit quantization.\n\
• **Video Post-Processing (`spandrel`, `spandrel-extra-arches`)**: Pure-PyTorch super-resolution & face-restoration loader (`SPAN`, `Real-ESRGAN`, `UltraSharp`, `CodeFormer`, `GFPGAN`) with zero `basicsr` compilation.\n\
• **Media & Audio I/O (`pillow`, `opencv-python-headless`, `imageio`, `imageio-ffmpeg`, `av`, `ftfy`, `soundfile`, `scipy`, `torchsde`, `librosa`, `einops`, `pyyaml`, `tiktoken`)**: Image resizing, face scoring/yaw detection, MP4 encoding, PyAV video frame extraction/probing, Wan prompt cleaning, WAV I/O, and FFmpeg video+audio muxing.\n\
• **Optional V2A Foley & Flow Audio (`mmaudio`, `hunyuanvideo_foley` + `audiotools`, `tangoflux` + `datasets`)**: Installed via `--no-deps` alongside safe runtime deps so modern PyTorch/Transformers/NumPy/Protobuf versions stay untouched.\n\
• **Native Video Preview**: Works out of the box on macOS (AVFoundation) and Windows (Media Foundation); on Linux, install GStreamer plugins (`gstreamer`, `gst-plugins-base/good/bad`, `gst-libav`).\n\
• **`llama.cpp` (`llama-server`)**: Optional fast C++ server for local GGUF prompt expansion and Vision I2T.",
            },
        ],
        related: &["overview", "audio", "hardware", "local-llm", "networking"],
    },
    KbArticle {
        id: "networking",
        category: "Networking",
        title: "Client / Server LAN Mode & Bundling",
        summary: "Run ligma on a GPU desktop with automatic Bearer token authentication and offload work seamlessly from a laptop on your LAN.",
        sections: &[
            KbSection {
                heading: "How Client / Server Mode Works",
                body: "ligma lets you turn a GPU desktop into an authenticated local network execution server while working on projects from a laptop (even one with no GPU):\n\
• **On your GPU Desktop**: Open **Settings -> Client / Server Networking** -> toggle **Enable LAN Server** ON (default TCP port `47820`, UDP discovery port `47821`). ligma automatically generates a 256-bit **Access Token** (copyable or regenerable in Settings) required via `Authorization: Bearer <token>` on all `/api/v1/*` routes, and ignores any client-supplied executable paths or extra CLI args.\n\
• Click **Initialize LAN** on the desktop to verify your LAN IP, test port binding, and check OS firewall rules (`ufw` / `firewalld` on Linux, macOS Application Firewall, or Windows Firewall).\n\
• **On your Laptop Client**: Open **Settings -> Client / Server Networking** -> click **Scan Local Network** (or enter `<desktop-ip>:47820` manually), paste the server's **Access Token**, and click **Connect**.\n\
• **In your Project's System Config**: Set **Execution Target (`Run On`)** to your connected server.\n\
• **Automatic Reconnect & Live Health Checks**: If your client opens before the server is running (or the server restarts or changes LAN IP), a silent background monitor probes offline remembered servers every **2s** (active project target) / **5s** (other saved servers), follows DHCP IP changes by `server_id` via UDP discovery fallback, quietly refreshes connected servers every **15s**, and automatically re-attaches any pending `.ligma-remote-job.json` as soon as the server comes back online.",
            },
            KbSection {
                heading: "Server-Driven Status, Warnings & Models",
                body: "When a project targets a connected LAN server, ligma evaluates title-bar hardware warnings, dependency warnings, preflight checks, `Auto-Adjust & Run`, and installed model dropdowns against the **server's** GPU, packages, and Hugging Face cache — not your laptop's. Note that the Hugging Face drawer always manages downloads on the local machine.",
            },
            KbSection {
                heading: "Streaming Bundles, Auto Re-Attach & Shared Visual Queue",
                body: "• **Job Bundling & Multi-Job LAN Pipelining**: When you click **Run Queue** on a client, ligma packs only the planned work items, System Config, and required reference assets into a checksummed `.ligma-bundle` stream, uploads it to `/api/v1/jobs`, streams live status/expanded-prompt/error reports back, and downloads generated outputs into your laptop's `outputs/` history. Multiple in-flight remote jobs are tracked in `.ligma-remote-job.json` with per-job **Cancel** controls so clients automatically re-attach after sleep or restart.\n\
• **LAN Queue Behavior (`Batching` vs. `Continuous`)**: In **Batching (Default)** mode, items added via **`+`** stay queued locally until you click **Run Queue (N)** (which remains clickable while earlier LAN jobs run so you can pipeline a second batch to the server anytime). In **Continuous** mode, once a LAN run is active, clicking **`+`** on an independent item immediately bundles and streams it to the server's `JobCoordinator`; if the new item chains from an in-flight upstream step, it waits briefly (`waiting for <upstream>`) and auto-streams the moment that upstream output finishes and downloads.\n\
• **Unified Server Queue**: A desktop running in Server Mode can still queue local projects normally. Local jobs, incoming remote generation batches, and on-demand client prompt expansion (`[LLM]`), Vision I2T (`[VLM]`), and Story Director (`POST /api/v1/story-character`) tasks all share one serialized GPU queue visible item-by-item in the Working Queue (`[LOCAL]`, `[FROM: <client>]` on the server, `[SERVER: <host>]` on the client) with per-item **`Kill Item`** / **`x`** and per-job **`Stop All`** controls.\n\
• **Manual Export/Import Bundles**: Export an entire project (`project.json`, `assets/`, `prompts/`, `outputs/`) to a portable `.ligma-bundle` file from the Projects drawer and import it safely on another machine.",
            },
        ],
        related: &["overview", "hardware", "system-config", "dependencies"],
    },
    KbArticle {
        id: "post-process",
        category: "Workflows",
        title: "Video Post-Processing (Upscale, RIFE, Face Restore & Polish)",
        summary: "Standalone video enhancement pipeline decoupled from generation: Spandrel & Diffusion VSR upscaling, RIFE v4.x interpolation & slow-mo, CodeFormer/GFPGAN face restoration, deflicker, stabilization, color/LUT grading, film grain, and encoding.",
        sections: &[
            KbSection {
                heading: "How Standalone Video Post-Processing Works",
                body: "Add a **`+ Video`** work item and choose **`Video Post-Process (Upscale / VFI / Enhance)`** at the top of its Model dropdown — or right-click any video in **Outputs** or **Assets** and click **Post-Process Video...**. Because post-processing is decoupled from video generation, you can take a single generated clip, queue multiple immutable snapshots with different recipes (e.g. 2× Cinema vs. 4K 60fps vs. 0.5× Slow-Motion), and never re-run the upstream video model. The tree badge switches to **`POST`**, prompt fields hide automatically, and the collapsible **Audio** sub-section remains available if you also want to layer or replace Foley/music.",
            },
            KbSection {
                heading: "Stage Order & Streaming Memory Architecture",
                body: "Pure-FFmpeg and Spandrel/FaceRestore/RIFE pipelines stream frames directly into FFmpeg (keeping RAM low even at 4K 60fps); enabling **Camera Stabilization** or experimental **Diffusion VSR** buffers native-resolution frames in RAM (stabilized in-place) before streaming to the encoder:\n\
1. **Stage 0 — Temporal Cleanup & Stabilization**: Optional pre-upscale `deflicker` / `atadenoise` / `hqdn3d` / `nlmeans` / Anime Clean + single-warp OpenCV optical-flow camera jitter stabilization.\n\
2. **Stage 1 — Spatial Upscaling**: Runs *before* RIFE so heavy neural SR runs on native frames (2×–4× faster). Supports classical FFmpeg (`Lanczos`, `Spline36`, `FSR-Style CAS`), pure-PyTorch **Spandrel** models (`SPAN ClearReality`, `Real-ESRGAN x2plus/x4plus`, `4x-UltraSharp`, `4x-Nomos8kSC`, `Real-ESRGAN AnimeVideo v3`, `Real-ESRGAN Anime 6B`, or any custom `.safetensors`/`.pth` checkpoint) with seamless cosine-blended tiling & Detail Blend, plus **Experimental Diffusion VSR** (`SeedVR2` / `FlashVSR`, requires a Diffusers-compatible checkpoint repo).\n\
3. **Stage 2 — Face Restoration**: Zero-`basicsr` OpenCV **YuNet** 5-point detector + EMA temporal landmark smoothing + Spandrel **CodeFormer** (adjustable Fidelity `w`) or **GFPGAN v1.4** with feathered elliptical blending.\n\
4. **Stage 3 — Frame Interpolation & Speed**: Pure-PyTorch **RIFE v4.25 / v4.26 / v4.22-lite** (plus zero-download FFmpeg MCI / Frame Blend) with Target FPS (`24`/`30`/`48`/`60`/`120`, supporting both upsampling and downsampling) or Multiplier (`2×`/`3×`/`4×`), Playback Speed (`0.25×`–`2.0×`), **Scene-Cut Guard**, **Anime Duplicate Dedup** (for animation on twos/threes), and optional **Ensemble/TTA**.\n\
5. **Stage 4 & 5 — Look, Film Grain & Encoding**: Single-pass BT.709-tagged FFmpeg filtergraph applying **Debanding**, **CAS / Unsharp**, **Color Look presets + tone sliders + `.cube` 3D LUTs**, **Film Grain** (applied last to remove synthetic AI sheen), and **H.264 / H.265 (8/10-bit) / ProRes 422 HQ / VP9** encoding (10-bit preserves Stage 4 deband/color-grade precision and reduces encoder banding) with lossless MP4 audio copy or automatic AAC/`atempo` transcoding.",
            },
            KbSection {
                heading: "Multi-Clip Post-Processing, Video Concat & AI Seam Transitions",
                body: "Both standalone **`+ Concat`** (`CAT`) work items and **`Video Post-Process`** (`POST`) work items accept **multiple video clips** — drag individual or multi-selected clips from Assets/Outputs, chain upstream Video/Concat items, and reorder clips with **`↑`/`↓`**. When `POST` receives 2+ clips, a collapsible **CLIP STITCHING & TRANSITIONS** card appears automatically: optical-flow **Camera Stabilization** runs *per clip before stitching* (so stabilization never glitches across cuts), clips are stitched with transitions into a visually lossless intermediate, and Upscaling / Face Restore / RIFE / Look / Encoding then run in a single pass.\n\
• **AI-Optimal Seam Tools**: Enable **Drop Duplicate Bridge Frame** to automatically strip identical boundary frames from last-frame-chained (FLF2V) AI clips, use **Join Tail/Head Trim** (`0–8` frames) to trim drifting diffusion boundary frames, or choose **RIFE Optical-Flow Morph** (`rife_morph`) to synthesize smooth motion-interpolated bridge frames across mismatched AI cuts (automatically falls back to Crossfade if PyTorch/RIFE weights are unavailable).\n\
• **FFmpeg Transitions & Per-Join Overrides**: Pick a uniform default (`Hard Cut`, `Crossfade`, `Dissolve`, `Dip to Black/White`, `Smooth Left/Right/Up/Down`, `Zoom In`, `Circle Open`, `Radial`, or `RIFE Optical-Flow Morph`), then click any **`Join N→M`** pill between clips to override individual boundaries without changing the rest.\n\
• **Lossless Copy vs. Re-Encode (`+ Concat`)**: Standalone Concat keeps **Match Clip 1** FPS and uses zero-loss stream copy (`-c copy`) whenever all joins are Hard Cut with no trims/dedup and every clip matches in codec, pixel format, dimensions, FPS, and audio; otherwise it re-encodes cleanly with your selected H.264 / H.265 (8/10-bit) / ProRes 422 HQ / VP9 settings.",
            },
            KbSection {
                heading: "Choosing the Right Recipe (Realistic vs. Animated)",
                body: "• **Realistic AI Video (Wan 2.2 / LTX-2 / HunyuanVideo)**: Start with **Realistic — Cinema 2× Upscale** (`SPAN ClearReality` + `Subtle Deflicker` + `CAS` + `Fine 35mm Grain`). Dial **Detail Blend** to `0.80–0.90` if skin looks too crisp, and add **CodeFormer (Fidelity 0.75)** for medium/wide human shots.\n\
• **Anime / 2D Animation**: Use **Anime / 2D — Crisp 1080p** (`AnimeVideo v3` + `Anime Clean` + `Deband`) or **Anime / 2D — Smooth 60fps** (`Anime 6B` + `RIFE v4.25` with **Anime Duplicate Dedup** ON).\n\
• **Zero-Download / CPU-Only**: Choose **Quick Polish (No AI Download)** for instant `FSR-Style CAS` + `Deflicker` + `Deband` + `Film Grain` purely in FFmpeg.\n\
• **Weights**: Curated small checkpoints (~2.5–67 MB SR, ~22 MB RIFE, ~350 MB face restore) appear under **Video Post-Processing** in the Hugging Face Drawer for pre-downloading and also auto-download cleanly on first run.",
            },
        ],
        related: &["models", "work-items", "hardware", "audio", "dependencies"],
    },
];

pub fn find_article(id: &str) -> &'static KbArticle {
    KB_ARTICLES
        .iter()
        .find(|a| a.id == id)
        .unwrap_or(&KB_ARTICLES[0])
}

/// Filters Knowledge Base articles matching `query` using tokenized multi-word AND matching
/// across title, category, summary, section headings, and section body text (case-insensitive).
pub fn search_articles(query: &str) -> Vec<&'static KbArticle> {
    let tokens: Vec<String> = query
        .split_whitespace()
        .map(|tok| tok.to_ascii_lowercase())
        .filter(|tok| !tok.is_empty())
        .collect();
    if tokens.is_empty() {
        return KB_ARTICLES.iter().collect();
    }
    KB_ARTICLES
        .iter()
        .filter(|a| {
            let title = a.title.to_ascii_lowercase();
            let category = a.category.to_ascii_lowercase();
            let summary = a.summary.to_ascii_lowercase();
            tokens.iter().all(|tok| {
                title.contains(tok)
                    || category.contains(tok)
                    || summary.contains(tok)
                    || a.sections.iter().any(|s| {
                        s.heading.to_ascii_lowercase().contains(tok)
                            || s.body.to_ascii_lowercase().contains(tok)
                    })
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kb_articles_are_valid_searchable_and_cross_linked() {
        assert!(KB_ARTICLES.len() >= 10);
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
        // Tokenized multi-word AND search matches terms across different sections/sentences.
        let multi_hits = search_articles("group offload ideogram");
        assert!(multi_hits.iter().any(|a| a.id == "hardware"));
        let shortcut_hits = search_articles("Ctrl+S Escape");
        assert!(shortcut_hits.iter().any(|a| a.id == "shortcuts"));
        let lora_black_hits = search_articles("black image lora");
        assert!(lora_black_hits.iter().any(|a| a.id == "loras"));
        let custom_lora_hits = search_articles("custom lora .ligma-lora-meta.json");
        assert!(custom_lora_hits.iter().any(|a| a.id == "loras"));
        let lokr_hits = search_articles("lokr sequential_cpu");
        assert!(lokr_hits.iter().any(|a| a.id == "loras"));
        let pp_hits = search_articles("RIFE CodeFormer SeedVR2");
        assert!(pp_hits.iter().any(|a| a.id == "post-process"));
    }
}
