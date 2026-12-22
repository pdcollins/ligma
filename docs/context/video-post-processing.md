# Video Post-Processing (`video_post_process`)

Standalone video post-processing adapter decoupled from video generation. Selectable as **`Video Post-Process`** (`model_id: "video-post-process"`, `ModelAdapter::VideoPostProcess`, tree badge `POST`) inside any `VideoGenerate` work item's Model dropdown, or via right-click **"Post-Process Video..."** on video Outputs/Assets.

## Pipeline Order & Streaming Architecture

Pure-FFmpeg fast-path jobs and Spandrel SR / Face Restore / RIFE pipelines stream frame-by-frame from CFR-normalized FFmpeg decode (`-fps_mode cfr` + exact rational FPS, rotation-aware display dimensions) through neural stages into a single-pass FFmpeg rawvideo (`rgb24`) stdin encoder pipe (atomic temp file + `os.replace`, background `stderr` drain thread, `-nostdin`) so 4K 60fps clips stay memory-bounded. Enabling **Camera Stabilization** (`stabilize`) or experimental **Diffusion VSR** buffers native-resolution frames in RAM (stabilized in-place with a single combined affine+zoom warp) before streaming out:

1. **Stage 0 — Temporal Cleanup & Stabilization** (`worker/postprocess/ffmpeg_filters.py`, `stabilize.py`):
   - Modes: `off`, `subtle_deflicker` (`deflicker` + `atadenoise`), `temporal_denoise_hq` (`atadenoise` + `hqdn3d`), `strong_denoise_nlmeans` (`nlmeans`), `anime_clean` (`hqdn3d` edge-preserving).
   - Optional OpenCV LK optical-flow trajectory smoothing + single-warp center crop-zoom (`stabilize`, buffers native-res frames in-place).
2. **Stage 1 — Spatial Upscaling** (`upscaler.py`, `diffusion_vsr.py`):
   - **Classical (zero download):** `lanczos`, `spline36`, `fsr_style_cas` (`lanczos` + `cas`).
   - **Spandrel Neural SR** (pure PyTorch via `spandrel` + `spandrel-extra-arches`, zero `basicsr`, cosine-blended tiling + `detail_blend`):
     - Realistic: `span_clear_reality` (`skbhadra/ClearRealityV1`), `real_esrgan_x2plus`/`x4plus` (`ai-forever/Real-ESRGAN`), `ultra_sharp_4x` (`Kim2091/UltraSharp`), `nomos_8k_sc_4x` (`Phips/4xNomos8kSC`).
     - Anime/2D: `real_esrgan_anime_video_v3` (`nateraw/real-esrgan`), `real_esrgan_anime_6b` (`amd/realesrgan-x4plus-anime-6b`).
     - Custom: `custom_spandrel` (any cached HF repo or project-relative `.safetensors`/`.pth`, automatically packed into LAN job bundles).
   - **Experimental Diffusion VSR:** `seed_vr2` / `flash_vsr` (requires a Diffusers-compatible checkpoint repo with mainline `model_index.json`; omitted from default recipes & HF suggestions with a preflight Warning). Chunks in `4n+1` overlapping temporal windows (padding short tails to `4n+1` and trimming back) and loads before decoding frames.
   - Target sizing: `scale_factor` (`1.0×`–`4.0×`) or `target_resolution` (`720p`/`1080p`/`1440p`/`2160p`, aspect-preserving, even H.264 pixels; fast path enforces even dimensions when upscale is off).
3. **Stage 2 — Face Restoration** (`face_restore.py`):
   - OpenCV `cv2.FaceDetectorYN` (`opencv/face_detection_yunet`, ~230 KB ONNX) 5-point landmarks + temporal EMA smoother + 512×512 affine align + Spandrel `codeformer` (fidelity `w`) or `gfpgan_v14` + feathered elliptical paste-back.
4. **Stage 3 — Frame Interpolation & Speed** (`rife.py`):
   - Self-contained pure-PyTorch RIFE v4.x (`IFNet`, inferred `Head` conv width, zero-missing-key check, `pad_div = max(scale_list) * 4` = `64`/`128` for 720p/1080p+, MPS-safe FP32 `grid_sample`, UHD `scale=0.5` at ≥1080p): `rife_425`, `rife_426`, `rife_422_lite`, plus zero-download `ffmpeg_mci` and `ffmpeg_blend`.
   - Supports arbitrary `target_fps` (both upsampling e.g. `16→60fps` and downsampling e.g. `30→24fps` / `2×` speed) or `multiplier` (`2×`/`3×`/`4×`), `speed_factor` (`0.25×`–`2.0×`), `scene_cut_threshold`, `anime_dedup`, and `ensemble` (TTA).
5. **Stage 4 & 5 — Look, Grain & Encoding** (`ffmpeg_filters.py`):
   - Debanding (`off`/`subtle`/`medium`/`strong`), sharpening (`cas`/`unsharp`), built-in color presets + tone sliders + project-relative `.cube` 3D LUTs (async UI import, FFmpeg double-pass quote escaping, bundled automatically in `.ligma-bundle`), photographic film grain (`fine_35mm`/`medium_film`/`heavy_16mm`, applied last), and BT.709 matrix/color tags.
   - Codecs: `h264` (`.mp4`, CRF 10–30), `h265` (`.mp4`, CRF 12–34, `-x265-params log-level=error`, `-tag:v hvc1`, optional 10-bit), `prores_422_hq` (`.mov`, `yuv422p10le`), `vp9` (`.webm`, CRF 15–45, `-deadline good -cpu-used 2`, optional 10-bit). Note: neural frames stream as `rgb24`; 10-bit output preserves Stage 4 FFmpeg deband/grading precision and reduces encoder banding. Switching codecs auto-syncs `output_path` extension and validates codec/container compatibility.
   - Audio: `keep_original` (stream-copy for MP4-compatible codecs at `1.0×`, auto-transcode to AAC for PCM/non-MP4 codecs, or chained `atempo` when speed ≠ `1.0×`) or `strip_audio`.

## Validation, Weight Storage & Preflight

- `VideoPostProcessConfig::sanitize()` clamps all numeric fields, snaps `diffusion_chunk_frames` half-up to `4n+1` (`5..=65`, matching Python), reconciles per-codec CRF bounds, and normalizes optional paths; `sync_preset_match()` tracks recipe vs. `Custom` automatically.
- Preflight validates video-only input extensions (`VIDEO_EXTS`: `mp4`, `mov`, `mkv`, `webm`, `avi`, `m4v`), warns on >1 inputs, checks missing `.cube` LUT / local Spandrel weights on disk, downgrades CPU-only to a Warning for non-VSR post-processing, and uses `needs_tiling_hint(vram_gb)` respecting `target_mode`.
- Curated small weights (~2.5–67 MB SR, ~22 MB RIFE, ~230 KB YuNet, ~350 MB face restore) classify under `ModelCategory::PostProcessing` in the Hugging Face Drawer for pre-downloading, and auto-download cleanly via `huggingface_hub.hf_hub_download` on first run if missing.
- Pure-FFmpeg recipes (`QuickFfmpegPolish`, classical scale + FFmpeg VFI + polish) require zero Python neural packages or GPU.
- Neural SR & face restoration require `spandrel` + `spandrel-extra-arches` (installed automatically by `Settings → Runtime Dependencies`). RIFE uses pure PyTorch/NumPy (no OpenCV required).
