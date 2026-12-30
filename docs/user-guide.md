# ligma User Guide

Welcome to **ligma** — a native desktop studio for local image generation, consistent character dataset & LoRA creation, video and audio synthesis, video post-processing, local LLM prompt expansion, and LAN GPU offloading.

> **How this guide is organized:** Section 1 walks you step-by-step through the **Character Consistency & LoRA Dataset Studio** workflow (turning a single generated character image into a reusable character LoRA). Sections 2–12 cover every other capability in **ligma** so you can use this document as a complete end-to-end manual.

---

## Table of Contents

1. [How to Use: Character Consistency & LoRA Dataset Studio](#1-how-to-use-character-consistency--lora-dataset-studio)
2. [Story Director (`+ Story` -> Character Dataset)](#2-story-director--story---character-dataset)
3. [Getting Started & First-Run Setup](#3-getting-started--first-run-setup)
4. [Projects, Workspace Tree, Folders & History Restore](#4-projects-workspace-tree-folders--history-restore)
5. [Image Generation, Reference Editing & Local AI Prompting](#5-image-generation-reference-editing--local-ai-prompting)
6. [Built-In LoRA Training (`+ LoRA`) & Multi-LoRA Stacking](#6-built-in-lora-training--lora--multi-lora-stacking)
7. [Video Generation & Audio Soundtracks (`+ Video`, `+ Audio`)](#7-video-generation--audio-soundtracks--video--audio)
8. [Video Concatenation, Transitions & Video Post-Processing (`+ Concat`, `POST`)](#8-video-concatenation-transitions--video-post-processing--concat-post)
9. [Working Queue, Variations & Preview Controls](#9-working-queue-variations--preview-controls)
10. [Apple Silicon Guide (PyTorch MPS & Native MLX)](#10-apple-silicon-guide-pytorch-mps--native-mlx)
11. [LAN Client / Server Offloading & Portable Bundles](#11-lan-client--server-offloading--portable-bundles)
12. [Keyboard Shortcuts & Troubleshooting](#12-keyboard-shortcuts--troubleshooting)

---

## 1. How to Use: Character Consistency & LoRA Dataset Studio

**Goal:** Start with **one single character image** (generated in ligma or imported from disk), synthesize **15–25 consistent, varied photos** of that exact character across angles, expressions, lighting, and outfits, verify identity mathematically, and train a **reusable `.safetensors` LoRA** you can drop into any future scene.

![Character Consistency Studio](media/character-studio.png)

### At a Glance

```text
Single Hero Image
   │
   ▼  Right-click -> "Build Character Dataset..."
[CHAR] Character Consistency Studio
   ├─► (Optional) Analyze Hero (VLM)  ──► Separates face/hair traits from removable hero outfit/backdrop
   ├─► (Optional) Tailor Shots (LLM)  ──► Adapts scenes & wardrobes to any genre/world theme
   │
   ├─► Step 1: Run Stage 1 Anchors    ──► 8 neutral studio angles (or 2x2 Turnaround Auto-Split)
   │           Promote 1–3 Anchors    ──► Locks 3D face & body geometry across yaw/pitch
   │
   ├─► Step 2: Run Stage 2 Dataset    ──► 12 / 20 / 32 / Custom (8–64) multi-ref scenes × Best-of-K seeds
   ├─► Step 3: Score & Curate         ──► CPU YuNet + SFace / ArcFace ONNX / Vision LLM judge
   │           Polish Small Faces     ──► Optional CodeFormer/GFPGAN polish on full-body shots (<140 px)
   │           Re-roll outliers       ──► 1-click fresh seed on any weak shot
   │
   ▼  Click "Create LoRA Trainer ->"
[LORA] Built-In LoRA Trainer (Character Preset + Anti-Bleed Captions)
   │
   ▼  Run Queue -> outputs/<character>.safetensors
Right-click LoRA -> "Use LoRA in New Image..."  ──► Consistent character in any future scene!
```

### Before You Start: Recommended Models

You need at least **one reference-capable image model** (for dataset synthesis) and **one LoRA-trainable base model** (for training):

| Role | Recommended Models (Download in **HF → Models**) | Notes |
| --- | --- | --- |
| **Dataset Synthesis (`CHAR`)** | `black-forest-labs/flux-3-image-klein` *(16-step, up to 10 refs)*, `black-forest-labs/FLUX.2-klein-9b-kv` *(fastest 4-step Multi-Ref)*, `Qwen/Qwen-Image-Edit-2511` *(strongest Multi-Ref pose/angle edits)*, `black-forest-labs/FLUX.1-Kontext-dev` *(Single-Ref)*, `black-forest-labs/FLUX.2-dev`, `ideogram-ai/Ideogram-4.6-dev` | If you only have `SDXL` or `FLUX.1-dev`, enable the built-in **IP-Adapter FaceID** toggle shown automatically in the `CHAR` panel. |
| **LoRA Training (`+ LoRA`)** | `black-forest-labs/FLUX.2-klein-base-9B` (or `base-4B`), `black-forest-labs/FLUX.1-dev`, `Tongyi-MAI/Z-Image`, `Qwen/Qwen-Image`, or `stabilityai/stable-diffusion-xl-base-1.0` | Prefer **undistilled base** checkpoints for training; a LoRA trained on `FLUX.2-klein-base-9B` loads cleanly onto fast 4-step `FLUX.2-klein-9b-kv` at inference time. |
| **Optional Vision / Text LLMs** | Vision: `Qwen/Qwen2.5-VL-7B-Instruct-GGUF` (with `*mmproj*.gguf`) · Text: `Qwen/Qwen3-8B-GGUF` | Unlocks **Analyze Hero (VLM)**, **Vision LLM** scoring for stylized/anime/non-human characters, and **Tailor Shots (LLM)** theme rewriting. |

---

### Step-by-Step Walkthrough

#### Step 1 — Start from Your Single Hero Character Image
1. Generate a clear, well-lit portrait of your character using `+ Image` (or import an existing portrait into **Assets**).
   - *Tip:* A clean head-and-shoulders or chest-up front/3/4 portrait with crisp eyes and unobstructed hair makes the strongest hero seed.
2. **Right-click** that image in **Outputs**, **Assets**, or the **Preview bar** and choose **`Build Character Dataset...`** *(or click **`+ Character`** in the Work Items header and drag your hero image into the `HERO REFERENCE` box)*.
3. ligma creates a **`CHAR`** work item, automatically selects your best cached reference-capable model (badged `Multi-Ref` or `Single-Ref`), and opens the **Character Consistency Studio** panel.

#### Step 2 — Configure Identity Profile & Anti-Bleed Settings
Inside **IDENTITY & DATASET PROFILE**:
1. **Character Name:** Name your character (e.g., `Mira Vance`). ligma automatically files all generated dataset photos into a dedicated `Outputs / Character: Mira Vance` folder.
2. **Trigger Word & Class Token:** Choose a rare, unique trigger token + natural class noun (e.g., `mira9k` + `woman`, or `kairo7` + `man`, or `milo9k` + `orange tabby cat`). Never wrap the trigger word in quotes.
3. **Domain Style:** Pick `Photo`, `Cinema`, `3D`, `Anime`, or `Custom`.
4. **Keep Signature Outfit:**
   - Leave **OFF** *(recommended for realistic characters)* so Stage 2 varies clothing across every shot — otherwise the character's original shirt bakes permanently into the trigger word.
   - Turn **ON** for costumed, armored, or fictional characters who should always wear the same signature outfit.
5. *(Optional)* Click **`Analyze Hero (VLM)`** in the Hero Reference card. Your local Vision LLM inspects the hero photo once and separates **Immutable Traits** (face geometry, eyes, hair, freckles) from **Removable Hero Traits** (the hero photo's original shirt/background, which Stage 2 prompts will explicitly replace).
6. *(Optional)* Add **Signature Accessories & Concept Tags** beneath *Immutable Traits* (e.g., `ohwx_boots`, `ohwx_glasses`) for recurring items that should get their own secondary LoRA trigger tags — each tag injects its visual description *only* into generation prompts and its clean caption phrase into LoRA training captions across balanced contrast shots.
7. *(Optional)* Expand **Model Generation Tuning** to override per-character Steps, Guidance Scale, Max Ref Dim (`768`/`1024`/`1536 px`), or Negative Prompt (undistilled base checkpoints like `FLUX.2-klein-base-9B` and `FLUX.3-base` automatically default to higher step counts, CFG, and micro-detail cues).
8. *(Optional)* Enter a **Scene Theme (LLM)** (e.g., *"1920s noir detective"* or *"cyberpunk neon courier"*) and click **`Tailor Shots (LLM)`** to adapt all Stage 2 environments, lighting, and outfits to your world while preserving exact framing scales and camera angles.

#### Step 3 — Run Stage 1 (Canonical Studio Anchors)
Why Stage 1 first? Generating 20 scenes straight from a single frontal portrait causes side profiles and full-body shots to drift in inconsistent directions. Building clean neutral studio angles first locks 3D facial and body geometry.

1. Choose between the two Stage 1 modes:
   - **Individual Anchors *(default, recommended)*:** Generates **8** full-resolution studio views (*Front Neutral*, *3/4 Left*, *3/4 Right*, *Left Side Profile*, *Right Side Profile*, *Full-Body Front*, *Full-Body Left Profile*, and *Full-Body Right Profile*).
   - **2×2 Sheet Auto-Split *(optional toggle)*:** Generates a single-pass 1536×1536 2×2 turnaround grid (shared self-attention across all 4 panels maximizes cross-angle cohesion) and automatically trims borders & splits it into individual anchor images.
2. Click **`1. Run Anchors`** in the **WORKFLOW & COVERAGE** card (or **Run Stage 1 (Anchors)** below).
3. When Stage 1 completes, click **`View`** on each anchor to inspect it in the Preview pane:
   - Click **`Re-roll`** on any angle that drifted.
   - Click **`Anchor`** on your **1–3 strongest views** (typically Front + 3/4 Left + Full-Body or Side Profile) so they turn green (`Anchored`).

> **How anchors work in Stage 2:** Multi-Ref models (`FLUX.3 Image Klein`, `FLUX.2-klein`, `Qwen-Image-2.1`, `Qwen-Image-Edit`, `FLUX.2-dev`, `Ideogram 4.6`) receive `[Hero, Promoted Anchors...]` together on every Stage 2 shot. Single-Ref models (`FLUX.1-Kontext`) automatically route each Stage 2 shot to its closest-angle promoted anchor (profiles use your profile anchor; full-body shots use your full-body anchor).

#### Step 4 — Run Stage 2 (Diverse LoRA Dataset)
1. Pick a **Dataset Pack** size:
   - **`Compact (12)`** — fast test run (~12–16 total images with Stage 1 + Hero).
   - **`Standard (20)`** *(recommended)* — balanced 20-shot matrix covering close-ups, medium portraits, waist-up, 3/4, full-body, profiles, varied expressions, lighting moods, and outfits.
   - **`Full (32)`** — maximum angle, expression, and lighting generalization.
   - **`Custom (8–64)`** — dial an exact **`Stage 2 Shots`** count (`8–64`, default `40`) and click **`Build N Shots`** to procedurally generate diverse non-repeating scenes while preserving Stage 1 anchors, edits, and curation locks. *(Advisory: above 48 shots may slightly dilute likeness.)*
2. Set **`Candidates / Shot (K)`**:
   - `1x` for fast single-pass generation.
   - `2x`–`3x` *(recommended for highest likeness)* for **Best-of-K curation** — generates multiple seeds per shot and automatically picks the highest-identity match.
3. Click **`2. Run Dataset`**. Every shot runs through the standard Working Queue (loading your diffusion model **once** and reusing it across all shots, working identically locally on CUDA/ROCm/MPS/MLX and over LAN offload!).
   - *Tip:* Click any shot's label (`▸ Window Light Close-Up`) to expand an inline preview of its exact composed adapter prompt and anti-bleed LoRA caption.

#### Step 5 — Verify Identity, Polish Small Faces & Re-Roll Outliers
When the batch finishes (if **Auto-Score After Run** is ON) — or whenever you click **`3. Score`**:
- ligma scores every generated candidate on CPU (~30 ms/image, zero GPU contention) using your chosen **Scoring Engine**:
  - **`Auto (SFace + VLM)`** *(default)*: Fast OpenCV **YuNet + SFace ONNX** cosine similarity + 5-point head yaw estimation (`Front` / `3/4 L` / `3/4 R` / `Prof L` / `Prof R`) + face pixel resolution + Laplacian sharpness + perceptual **dHash** duplicate detection; automatically falls back to **Vision LLM** visual judging if no human face is detected (anime, stylized 3D, animals, robots).
  - **`SFace`**: Pure CPU OpenCV YuNet + SFace (~37 MB ONNX, zero extra deps).
  - **`ArcFace (ONNX)`**: Higher-precision 512-D InsightFace ArcFace ResNet-50 (`w600k_r50.onnx` via `onnxruntime`, gracefully falls back to SFace if absent).
  - **`Vision LLM`**: Side-by-side visual judge comparing Hero vs. Candidate via your local Vision LLM.
- Adjust **`Min Identity Score`** (default `0.42`; side profiles automatically relax by `-0.10` and full-body shots by `-0.05`).
- Check the **WORKFLOW & COVERAGE** card: aim for **12–25 kept images** covering Close-Up, Portrait, Profile, and Full-Body across multiple yaw angles.
- **Fine-tune any shot:**
  - Click `#1`, `#2`, `#3` candidate pills (when `K > 1`) to swap between candidates.
  - Toggle **`Kept` / `Skip`** to include or exclude any shot manually.
  - Click **`Re-roll`** on any red/low-score or `Dup`-flagged shot for a fresh seed.
  - Click **`Polish Small Faces`** in the Stage 2 toolbar to run CodeFormer/GFPGAN detail restoration on selected full-body/wide shots whose face is smaller than `140 px` (improves LoRA facial sharpness on full-body renders).

#### Step 6 — One-Click LoRA Trainer Handoff & Training
1. Click **`4. -> LoRA (N)`** (or **`Create LoRA Trainer (N imgs) ->`** at the bottom of the panel).
2. ligma creates (or updates) a linked **`+ LoRA`** work item pre-configured with:
   - **Training Goal:** `Character / Person` preset (`rank 16`, `alpha 16`, `Attention + MLP`, `face-aware cropping ON`, `random flip OFF`).
   - **Training Dataset:** Your Hero image + every `Kept` shot, each pre-filled with an **anti-bleed caption** (`mira9k woman, medium three-quarter right portrait, wearing an olive jacket, golden hour rim light...` — describing variable scene/outfit/lighting traits while omitting immutable facial traits).
   - **Base Model:** Automatically selects your best cached trainable base checkpoint matching your model family (`FLUX.2-klein-base-9B`/`4B`, `FLUX.1-dev`, `Z-Image`, `Qwen-Image`, or `SDXL`).
3. *(Optional)* Review captions or keep **Vision Auto-Caption** enabled if you want Vision LLM to caption any manually added images.
4. Click **`+`** on the `+ LoRA` work item and click **`Run Queue`** (or right-click the item → **`Run This Item`** to start immediately). Watch live loss, LR, and periodic validation preview samples!

#### Step 7 — Reuse Your Character Permanently in Any Scene
1. When training finishes, click the `.safetensors` output in **Outputs** to inspect its metadata card and validation preview.
2. Right-click the `.safetensors` output → **`Use LoRA in New Image...`** (or select it inside the **LORAS** dropdown of any compatible `+ Image` work item).
3. Write any new scene prompt containing your trigger phrase (e.g., `Editorial photograph of mira9k woman standing on a rainy Tokyo balcony at night, neon reflections, 50mm lens`) — **no reference image needed!**

> **Pro Tip — Round-2 "Bootstrap LoRA" for Extreme Poses:** Once you have a Round-1 draft LoRA (~500–600 steps), you can drag that `.safetensors` LoRA directly onto your `CHAR` work item (`InputRole::Lora`), re-roll difficult action/extreme-angle shots *combining* the draft LoRA + Hero reference, and re-train a rock-solid final LoRA on the upgraded dataset!

### Quick Troubleshooting (Character Studio)

| Symptom | Fix |
| --- | --- |
| Every generated photo copies the Hero's original shirt or background | Make sure **Keep Signature Outfit** is **OFF**, click **Analyze Hero (VLM)** (or type the hero shirt/background into **Removable Hero Traits**), and prefer `FLUX.3 Image Klein`, `FLUX.2-klein-9b-kv`, or `Qwen-Image-Edit-2511`. |
| Side profiles look like a different person | Run Stage 1 first, re-roll **Anchor: Side Profile** until faithful, click **`Anchor`** on it, then run Stage 2. |
| "No human face was detected" during scoring | Normal for anime, creatures, robots, or heavily stylized 3D characters. Switch **Scoring Engine** to **`Auto (SFace + VLM)`** or **`Vision LLM`** with a Vision GGUF configured in System Config. |
| Full-body shots have soft/blurry faces | Click **`Polish Small Faces`** in the Stage 2 toolbar before clicking **`-> LoRA`**. |
| Using `SDXL` or `FLUX.1-dev` and poses stay stuck to the hero crop | Ensure **IP-Adapter FaceID** is toggled **ON** (scale `0.55–0.75`) inside the `CHAR` panel so the reference transfers identity via cross-attention instead of img2img. |

---

## 2. Story Director (`+ Story` -> Character Dataset)

![Story Director Studio](media/story-studio.png)

Turn multi-paragraph story prose (setting, genre, character traits, recurring environments, wardrobe, lighting, and emotional tone) into a fully tailored 1:1 **`+ Character`** work item:

1. Click **`+ Story`** in the Work Items header (or click **`Import .txt/.md...`** inside the Story Director panel to load an existing text file).
2. Choose a **Dataset Pack** (`12` / `20` / `32` or **`Custom` `8–64`**), optional visual domain and outfit variation policy overrides, and optionally attach a **Hero Reference** image.
3. Click **`Generate Character from Story (LLM)`** (runs locally via `llama-server` or offloads over LAN via `POST /api/v1/story-character`). Pass 1 extracts a structured **Story Character Bible** (plus any recurring Signature Concept Tags) and an editable **Hero Portrait Prompt** (click **`+ Create Hero Image ->`** to spawn a linked `+ Image` work item); Pass 2 synthesizes all `8–64` Stage 2 shots in chunks of 8 while filling any unspecified details with transparent studio defaults.
4. Edit your prose anytime and click **`Update Linked Character (LLM)`** to refresh Stage 2 shots in place while keeping Stage 1 anchors, generated candidates, and curation locks intact.

---

## 3. Getting Started & First-Run Setup

### Installing Runtime Dependencies
1. Open **Settings** (gear icon on the left rail) → **Runtime Dependencies**.
2. Click **Install Required Dependencies** (or **Install Optional & Update Deps** for optional packages). ligma automatically creates an isolated Python `.venv`, detects your GPU backend (NVIDIA CUDA, AMD ROCm, or Apple Silicon MPS + native MLX), and installs PyTorch, Diffusers, Transformers, PEFT, OpenCV, Spandrel, and audio/video tools.
3. For local LLM prompt expansion and Vision I2T, install `llama.cpp` (`llama-server`) — see [docs/dependencies.md](dependencies.md) for one-line OS commands (`brew install llama.cpp`, `pacman`, etc.).

### Signing into Hugging Face & Downloading Models
1. Click **`HF`** on the left rail to open the **Hugging Face** drawer.
2. Click **Sign in with Hugging Face** (OAuth in your browser) or expand **Or paste token** to save a Hugging Face access token in your OS keychain (required for gated checkpoints like FLUX and Ideogram).
3. Browse **Suggested Models** (filtered automatically for your detected hardware tier), search **Models**, or switch to the **LoRAs** tab.
4. Click any repository to open the **Variant Inspector**: inspect exact byte sizes, pick specific GGUF quantizations (`Q4_K_M`, `Q6_K`, `Q8_0`) or Diffusers profiles, toggle Vision `*mmproj*.gguf` projectors, and download with live progress and cancellation.

### Configuring Project Hardware (`System Config`)
Click **System Config** at the top of the Workspace tree to configure project-level settings:
- **Device & Precision:** `Auto` picks CUDA / ROCm / MPS (and routes MLX repos automatically to native MLX on macOS). Use `bfloat16` on RTX 30xx/40xx/50xx and Apple M2+; use `float16` on older GPUs/M1.
- **Offload & Quantization:** On 12–16 GB NVIDIA GPUs, enable **4-bit NF4** or **Group Leaf / Model CPU Offload**. On Apple Silicon unified memory, use **`Staged Unload`** (plus `4-bit MLX` / `8-bit MLX`).
- **Local LLM & Vision LLM:** Enable and select cached GGUF models for prompt expansion and Vision image-to-text descriptions. ligma enforces strict GPU mutual exclusion and shuts down `llama-server` before diffusion starts so 100% of VRAM is free.

---

## 4. Projects, Workspace Tree, Folders & History Restore

![Retained Output History and Virtual Folders](media/outputs-history.png)

- **Portable Projects:** Every project lives in a self-contained folder with `project.json`, `assets/`, `outputs/`, and `.provenance/`. Open or create projects from the **Projects** drawer (folder icon on the left rail).
- **Work Items:** Add items via **`+ Image`**, **`+ Video`**, **`+ Audio`**, **`+ Concat`**, **`+ LoRA`**, **`+ Character`**, and **`+ Story`**. Drag any work item onto another work item (or its `References` row) to chain outputs automatically in a DAG.
- **Recursive Virtual Folders, Multi-Select & Cleanup:** Organize **ASSETS** and **OUTPUTS** into nested collapsible folders. Use `Cmd/Ctrl+Click`, `Shift+Click`, or `Cmd/Ctrl+A` to multi-select items, drag groups together into folders or onto work items, bulk-delete, or right-click → **`Train LoRA from Selected...`** / **`Train LoRA from Folder...`**. Right-click the **Outputs** header or any Outputs folder → **`Delete Unlinked Outputs...`** to preview reclaimable disk space and bulk-delete orphaned renders while preserving every output tied to a live or queued work item.
- **Non-Destructive Outputs & One-Click Restore:** Outputs are saved with immutable provenance snapshots and never silently overwritten. Right-click any output → **`Restore Work Item(s)`** to bring back the exact prompt, seed, model, tuning, and upstream references that produced it.

---

## 5. Image Generation, Reference Editing & Local AI Prompting

- **Simple vs. Advanced JSON Mode:** Select any work item's **Tuning** node to use clean, model-aware sliders, aspect presets (`16:9`, `4:3`, `1:1`, `3:4`, `9:16`), **`Small` / `Medium` / `Large` / `XL` / `Max`** output size tiers (`Max` exposes native 4K on `FLUX.3` & `Ideogram 4.6`, 4 MP on `FLUX.2` / `Qwen-Image` / `Z-Image`, and 1080p/2K on `MiniMax-H3` & `LTX-2.x`), LoRA pickers, and toggles — or switch the header toggle to **Advanced** to edit raw JSON directly (`Cmd+S` / `Ctrl+S` saves immediately; Simple controls autosave automatically).
- **Reference-Guided Editing:** Attach 1 or more images to **References** (drag from Assets, Outputs, upstream work items, or OS Finder/Explorer). Multi-reference editors (`FLUX.3 Image Klein`, `FLUX.2-klein-9b-kv`, `FLUX.2-dev`, `Qwen-Image-2.1`, `Qwen-Image-Edit-2511`, `Ideogram-4.6-dev`) condition on all attached references simultaneously.
- **Vision I2T Reference Descriptions:** With **Vision LLM** configured, select any attached reference in the tree and click **Generate** (or enable `Auto-Generate on Queue`) to write model-aligned reference descriptions automatically.
- **Local LLM Prompt Expansion:** Toggle **Prompt Expansion** under a work item's prompt (or click **Expand Now** in the editor) to expand short ideas into model-specific prompts (including structured `bbox` / `instruction_caption` JSON for **Ideogram 4.6** and 4-layer motion prompts for **Wan 2.2**) while keeping your original prompt untouched.

---

## 6. Built-In LoRA Training (`+ LoRA`) & Multi-LoRA Stacking

![Built-In LoRA Trainer](media/lora-train.png)

### Training Custom LoRAs (`+ LoRA`)
1. Click **`+ LoRA`** in the Work Items header (or hand off automatically from **`+ Character`**).
2. Select any cached trainable base model:
   - **`FLUX.2-klein`** (`base-9B`, `base-4B`, `9b-kv`, `9B`, `4B`)
   - **`FLUX.1`** (`FLUX.1-dev`, `FLUX.1-schnell`, `FLUX.1-Kontext-dev`)
   - **`Z-Image`** (`Z-Image`, `Z-Image-Turbo`)
   - **`Qwen-Image`** (`Qwen-Image`, `Qwen-Image-2512`)
   - **`SDXL`** (`stable-diffusion-xl-base-1.0` and SDXL fine-tunes)
3. Pick a **Training Goal** preset (`Character`, `Style`, `Object`, `Clothing`, `Concept`, or `Custom`) — automatically sets rank, steps, learning rate, face-aware cropping, horizontal flip, and Vision auto-captioning rules.
4. Drag 10–30 training images into the **TRAINING DATASET** dropzone (supports sibling `.txt` sidecar captions, manual per-image captions, or Phase 0 **Vision Auto-Caption**).
5. Run the queue. Training executes in 3 VRAM-friendly phases (VAE latent cache → Text Encoder embedding cache → PEFT denoiser training with gradient checkpointing & optional CUDA NF4 QLoRA) and saves an atomic Diffusers-compatible `.safetensors` file with embedded trigger metadata.

### Stacking & Using LoRAs
- Any downloaded HF LoRA (from **HF → LoRAs**) or project-trained `.safetensors` LoRA appears in the **LORAS** picker of compatible work items (automatically filtered by model family and size variant like `9B` vs `4B`).
- Stack multiple LoRAs with independent **Strength** sliders and per-LoRA **Trigger Word** auto-injection toggles. You can also drag a `+ LoRA` work item directly onto an `+ Image` work item (`InputRole::Lora`) to train and generate in a single queued batch.

---

## 7. Video Generation & Audio Soundtracks (`+ Video`, `+ Audio`)

- **Video Models:** Supports **Wan 2.2 / 2.1** (T2V, I2V, and First+Last Frame bridges), **MiniMax-H3** (omni-modal video + 32 kHz stereo audio with `<Picture N>` refs), **LTX-2 / 2.3 / 2.5** (synchronized audio-video) & **LTX-Video**, **HunyuanVideo 1.5 / v1**, and **CogVideoX / 1.5**.
- **Chaining Multi-Clip Stories:** Attach the previous video work item as `First Frame` on Clip 2 — ligma automatically extracts the final frame of Clip 1 and passes lexical prompt continuity to Local LLM expansion.
- **Post-Video Audio & Standalone `+ Audio`:**
  - Flip a Video work item's collapsible **Audio** toggle **ON** to generate a duration-matched soundtrack or synchronized Foley (`MMAudio`, `HunyuanVideo-Foley`, `Stable Audio Open`, `AudioLDM 2`, `MusicGen`, `TangoFlux`, `Bark`, `MiniMax-H3`, `LTX-2`, `MLX Audio`) and mux it via FFmpeg (**Replace** or **Mix** with gain control).
  - Click **`+ Audio`** for standalone `.wav` music, SFX, or speech synthesis.

---

## 8. Video Concatenation, Transitions & Video Post-Processing (`+ Concat`, `POST`)

![Video Post-Processing](media/post-process.png)

- **Video Concat (`+ Concat`):** Drag multiple video clips in order, choose **Hard Cut** (automatic zero-reencode lossless stream copy when clips match!) or 12 transitions including **`RIFE Optical-Flow Morph`** (synthesizes smooth motion-interpolated bridge frames across AI cuts), plus **Drop Duplicate Bridge Frame** and head/tail seam trimming.
- **Standalone Video Post-Processing (`POST`):** Right-click any video Output/Asset → **`Post-Process Video...`** (or select `Video Post-Process` in a `+ Video` item's model dropdown). Supports single or multi-clip direct stitching plus:
  - **Super-Resolution:** 40+ Spandrel realistic/anime upscalers (`SPAN`, `Real-ESRGAN`, `4x-UltraSharp`, `Nomos8kSC`) or temporal diffusion VSR (**SeedVR2**, **FlashVSR**).
  - **Face Restoration:** OpenCV YuNet 5-point temporal-smoothed alignment + **CodeFormer** / **GFPGAN v1.4**.
  - **Frame Interpolation:** Pure-PyTorch **RIFE v4.x** (`2x`/`4x` FPS or slow motion).
  - **Polish & Encode:** Deflicker, optical-flow camera stabilization, exposure/color/3D `.cube` LUT grading, film grain, and **H.264 / H.265 (8/10-bit) / ProRes 422 HQ / VP9** export.

---

## 9. Working Queue, Variations & Preview Controls

- **Immutable Snapshots:** Clicking **`+`** on any work item freezes an immutable snapshot into the **Working Queue** — you can immediately keep editing your work item without changing what is queued.
- **Batching vs. Continuous Mode:** Switch in **Settings → Queue Behavior**. *Batching* stages snapshots until you click **Run Queue**; *Continuous* starts automatically as you add items.
- **Generate Variations:** Right-click any Image, Video, or Audio work item → **`Generate Variations...`** to queue 1–100 unique random-seed snapshots cleanly without cluttering your Work Items list.
- **Queue Output Folder Routing:** Use the **Outputs** folder dropdown next to **Run Queue** to route an entire batch (or create a `+ New Folder...` inline) straight into a chosen Outputs folder.
- **Per-Item Control:** Use **`Kill Item`** / **`Stop All`** on running items, **`x`** / **`-`** to cancel individual queued items, **`Retry Failed`** for failed snapshots, and **`Clear Done`** to tidy completed history.
- **Preview Pane:** Scroll-wheel zoom & drag-pan on images, native hardware-accelerated MP4 video & WAV audio playback (with scrubber, volume, and loop toggle), and detailed Error Reports with 1-click Copy/Export.

---

## 10. Apple Silicon Guide (PyTorch MPS & Native MLX)

On macOS Apple Silicon (M1–M5+), ligma provides first-class unified-memory optimization:
- **Live `GMEM` & CPU Telemetry:** The bottom-right System Monitor samples Metal GPU compute utilization, unified GPU memory (**`GMEM`** against Metal's working-set limit), and host CPU usage natively without `sudo`.
- **Unified-Memory `Staged Unload`:** In `System Config`, select **`Staged Unload`** offloading to stage inactive components off Metal between encoding, denoising, and VAE decode instead of wasteful CUDA-style CPU offloading.
- **Native MLX Acceleration:** Select **Device = `MLX`** (or download any `mlx-community/*` / `mflux-community/*` repo, or pick **`4-bit MLX`** / **`8-bit MLX`** quantization) to accelerate **FLUX.3 Image Klein**, **FLUX.2-klein**, **FLUX.1 / Kontext**, **Qwen-Image / Edit**, **Z-Image**, **SeedVR2**, **LTX-2**, **Wan 2.x**, and **MLX Audio** (`Kokoro`, `Qwen3-TTS`, `Dia`, `Chatterbox`, `F5-TTS`, `Stable Audio`, `MiniMax Music`) natively on Apple Silicon.
- **Memory Limits:** Tune optional **MLX Wired Limit (GB)** and **MLX Cache Limit (GB)** in `System Config` (automatically clamped to macOS Metal's safe working-set limit).

---

## 11. LAN Client / Server Offloading & Portable Bundles

![LAN Client / Server Mode and Working Queue](media/networking.png)

- **Running a LAN GPU Server:** On your desktop GPU machine, open **Settings → Client / Server Networking**, toggle **Enable LAN Server** ON, and note the advertised address and **Access Token** (or rely on UDP auto-discovery).
- **Connecting from a Laptop:** Open **Settings → Client / Server Networking**, select your discovered server (or add manually with Host/Port/Access Token), and connect. Your laptop automatically sees the server's GPU telemetry and cached models, offloads **Run Queue**, **Expand Now**, **Generate** (Vision I2T), **`+ Story`** (`Generate Character from Story (LLM)`), and **`+ Character`** batches transparently via `.ligma-bundle`, and downloads outputs straight back into your local project (with automatic reconnect after laptop sleep/restart!).
- **Portable `.ligma-bundle` Archives:** Export or import complete projects with all assets, references, and local LoRAs from the **Projects** drawer.

---

## 12. Keyboard Shortcuts & Troubleshooting

### Keyboard Shortcuts

| Shortcut | Action |
| --- | --- |
| `Cmd+S` / `Ctrl+S` | Save project immediately (and apply Advanced JSON edits) |
| `F2` / Double-click | Inline rename selected work item, folder, asset, or output |
| `Cmd/Ctrl+Click` | Toggle item in Assets / Outputs multi-selection |
| `Shift+Click` | Range-select items in Assets / Outputs |
| `Cmd/Ctrl+A` | Select all items in focused Assets / Outputs section |
| `Shift+Up` / `Shift+Down` | Reorder selected asset, output, or folder within its parent |
| `Delete` / `Backspace` | Delete selected item(s) (with confirmation modal) |
| `Escape` | Close active modal, dropdown, context menu, or clear multi-selection |

### Common Troubleshooting
- **Preflight Warning Modal Appears:** Review the Critical/Warning cards and click **`Auto-Adjust & Run`** to automatically snap grid dimensions, enable offload/quantization for your VRAM, or install missing deps.
- **Out of Memory (CUDA/MPS):** Enable **VAE Tiling & Slicing**, lower resolution to ~1 MP (`1024×1024` / `896×1152`), and use **4-bit NF4** (CUDA) or **`Staged Unload` + `4-bit MLX`** (Apple Silicon).
- **In-App Knowledge Base:** Click the **`?`** icon in the bottom-left rail (or any section header **`?`**) for searchable deep dives on every model family, parameter, and error recovery tip.
