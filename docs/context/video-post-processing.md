# Video Post-Processing (`video_post_process`)

Standalone video post-processing adapter decoupled from video generation. Selectable as **`Video Post-Process`** (`model_id: "video-post-process"`, `ModelAdapter::VideoPostProcess`, tree badge `POST`) inside any `VideoGenerate` work item's Model dropdown, or via right-click **"Post-Process Video..."** on video Outputs/Assets.

## Pipeline Order & Streaming Architecture

Frames stream from FFmpeg/PyAV through neural stages into a single-pass FFmpeg rawvideo (`rgb24`) stdin encoder pipe (atomic temp file + `os.replace`) so 4K 60fps clips stay memory-bounded:

1. **Stage 0 — Temporal Cleanup & Stabilization** (`worker/postprocess/ffmpeg_filters.py`, `stabilize.py`):
   - Modes: `off`, `subtle_deflicker` (`deflicker` + `atadenoise`), `temporal_denoise_hq` (`atadenoise` + `hqdn3d`), `strong_denoise_nlmeans` (`nlmeans`), `anime_clean` (`hqdn3d` edge-preserving).
   - Optional OpenCV LK optical-flow trajectory smoothing + center crop-zoom (`stabilize`).
2. **Stage 1 — Spatial Upscaling** (`upscaler.py`, `diffusion_vsr.py`):
   - **Classical (zero download):** `lanczos`, `spline36`, `fsr_style_cas` (`lanczos` + `cas`).
   - **Spandrel Neural SR** (pure PyTorch via `spandrel` + `spandrel-extra-arches`, zero `basicsr`, cosine-blended tiling + `detail_blend`):
     - Realistic: `span_clear_reality` (`skbhadra/ClearRealityV1`), `real_esrgan_x2plus`/`x4plus` (`ai-forever/Real-ESRGAN`), `ultra_sharp_4x` (`Kim2091/UltraSharp`), `nomos_8k_sc_4x` (`Phips/4xNomos8kSC`).
     - Anime/2D: `real_esrgan_anime_video_v3` (`nateraw/real-esrgan`), `real_esrgan_anime_6b` (`amd/realesrgan-x4plus-anime-6b`).
     - Custom: `custom_spandrel` (any cached HF repo or project-relative `.safetensors`/`.pth`).
   - **Phase 2 Diffusion VSR:** `seed_vr2` (`ByteDance-Seed/SeedVR2-3B`) and `flash_vsr` (`JunhaoZhuang/FlashVSR-v1.1`), chunked in `4n+1` overlapping temporal windows with cross-fade blending and `apply_offload`.
   - Target sizing: `scale_factor` (`1.5×`–`4×`) or `target_resolution` (`720p`/`1080p`/`1440p`/`2160p`, aspect-preserving, even H.264 pixels).
3. **Stage 2 — Face Restoration** (`face_restore.py`):
   - OpenCV `cv2.FaceDetectorYN` (`opencv/face_detection_yunet`, ~230 KB ONNX) 5-point landmarks + temporal EMA smoother + 512×512 affine align + Spandrel `codeformer` (fidelity `w`) or `gfpgan_v14` + feathered elliptical paste-back.
4. **Stage 3 — Frame Interpolation & Speed** (`rife.py`):
   - Self-contained pure-PyTorch RIFE v4.x (`IFNet`, MPS-safe FP32 `grid_sample`, UHD `scale=0.5` at ≥1080p): `rife_425`, `rife_426`, `rife_422_lite`, plus zero-download `ffmpeg_mci` and `ffmpeg_blend`.
   - Supports `target_fps` (`24`/`30`/`48`/`60`/`120`, arbitrary timestep) or `multiplier` (`2×`/`3×`/`4×`), `speed_factor` (`0.25×`–`2.0×`), `scene_cut_threshold` (skips morphing across cuts), `anime_dedup` (deduplicates static animation-on-twos frames), and `ensemble` (TTA).
5. **Stage 4 & 5 — Look, Grain & Encoding** (`ffmpeg_filters.py`):
   - Debanding (`off`/`subtle`/`medium`/`strong`), sharpening (`cas`/`unsharp`), built-in color presets + tone sliders + project-relative `.cube` 3D LUTs (bundled automatically in `.ligma-bundle`), photographic film grain (`fine_35mm`/`medium_film`/`heavy_16mm`, applied last).
   - Codecs: `h264` (`.mp4`), `h265` (`.mp4`, optional 10-bit `yuv420p10le`, `-tag:v hvc1`), `prores_422_hq` (`.mov`, `yuv422p10le`), `vp9` (`.webm`, optional 10-bit). Switching codecs auto-syncs `output_path` extension.
   - Audio: `keep_original` (stream-copy at `1.0×` or chained `atempo` when speed ≠ `1.0×`) or `strip_audio`. The Video work item's collapsible `Audio` sub-section also remains compatible for generating/muxing new Foley or music.

## Weight Storage & Preflight

- Curated small weights (~2.5–67 MB SR, ~22 MB RIFE, ~230 KB YuNet, ~350 MB face restore) and Diffusion VSR repos classify under `ModelCategory::PostProcessing` in the Hugging Face Drawer for pre-downloading, and auto-download cleanly via `huggingface_hub.hf_hub_download` on first run if missing.
- Pure-FFmpeg recipes (`QuickFfmpegPolish`, classical scale + FFmpeg VFI + polish) require zero Python neural packages or GPU.
- Neural SR & face restoration require `spandrel` + `spandrel-extra-arches` (installed automatically by `Settings → Runtime Dependencies`).
