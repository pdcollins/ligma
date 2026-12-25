# Audio Generation Models & Video+Audio Muxing

Concise reference for `ligma`'s Hugging Face audio model adapters (`worker/adapters/*.py`) and automatic FFmpeg video+audio merging.

## 1. Supported Audio Adapters

| Adapter ID | Repo IDs (HF Hub) | Library / Pipeline | License / Gating | Sample Rate | Key Params | Video Conditioning |
| --- | --- | --- | --- | --- | --- | --- |
| `stable_audio` | `stabilityai/stable-audio-open-1.0`, `stabilityai/stable-audio-open-small` | `diffusers.StableAudioPipeline` (`torchsde`, `soundfile`) | Gated (Stability Community) | 44.1 kHz stereo | `num_inference_steps` (100 / 8 for small), `guidance_scale` (7.0), `negative_prompt`, `audio_end_in_s`, `initial_audio_waveforms` | Duration inferred from video (`audio_end_in_s`) |
| `audioldm2` | `cvssp/audioldm2`, `cvssp/audioldm2-large`, `cvssp/audioldm2-music`, `cvssp/audioldm-l-full`, `ucsd-reach/musicldm` | `diffusers.AudioLDM2Pipeline` / `AudioLDMPipeline` / `MusicLDMPipeline` (`scipy`) | Ungated | 16 kHz mono | `num_inference_steps` (100), `guidance_scale` (3.5 / 2.0), `negative_prompt`, `audio_length_in_s` | Duration inferred from video (`audio_length_in_s`) |
| `musicgen` | `facebook/musicgen-small`, `medium`, `large`, `stereo-small/medium/large`, `melody`, `stereo-melody` | `transformers.MusicgenForConditionalGeneration` / `MusicgenMelodyForConditionalGeneration` | Ungated (CC-BY-NC-4.0) | 32 kHz mono/stereo | `guidance_scale` (3.0), `temperature` (1.0), `top_k` (250), `max_new_tokens` | `max_new_tokens = round(duration_s * codec_frame_rate)` (~50 tok/s); optional audio melody ref |
| `mmaudio` | `hkchengrex/MMAudio` (`large_44k_v2`, `medium_44k`, `small_44k`, `small_16k`) | Optional `mmaudio` package + `torchaudio` | Ungated (CC-BY-NC-4.0) | 44.1 kHz / 16 kHz | `num_steps` (25), `cfg_strength` (4.5), `negative_prompt` | **V2A**: directly feeds rendered video frames + probed duration & fps |
| `hunyuan_foley` | `tencent/HunyuanVideo-Foley` | Optional `hunyuanvideo_foley` package | Open-weight | 48 kHz | `num_inference_steps` (30), `guidance_scale` (4.5), `negative_prompt` | **V2A**: directly feeds rendered video frames + probed duration & fps |
| `tangoflux` | `declare-lab/TangoFlux` | Optional `tangoflux` package (`diffusers` DiT + Oobleck VAE) | Ungated | 44.1 kHz stereo | `steps` (25), `guidance_scale` (4.5), `duration` (up to 30s) | Duration inferred from video (`duration`) |
| `bark` | `suno/bark-small`, `suno/bark` | `transformers.BarkModel` + `AutoProcessor` | Ungated (MIT) | 24 kHz mono | `voice_preset` (e.g. `v2/en_speaker_6`), `temperature` (0.7) | Post-video speech/vocal track aligned/trimmed to video duration |
| `mlx_audio` | `mlx-community/Kokoro-82M-bf16`, `Qwen3-TTS-*`, `Dia-*`, `Chatterbox-*`, `F5-TTS-*`, `MiniMax-Music-*` | Optional `mlx-audio` (macOS Apple Silicon) | Ungated | 24–48 kHz | `voice_preset` (Kokoro `af_heart`, Qwen3-TTS `Vivian`), `temperature` (0.7), optional `audio_reference` for voice cloning | Post-video speech/music track trimmed to video duration; `stable_audio` & `musicgen` MLX repos also route here on macOS |

## 2. Standalone Audio Work Items & Video Parameter Inference

- **Standalone Audio (`WorkItemKind::AudioGenerate`, `+ Audio`):** Runs any dedicated audio adapter directly to an output `.wav` file using user-editable Simple Tuning controls (`duration_s`, `seed`, `steps`, `guidance_scale`, `temperature`, `top_k`, `voice_preset`, plus optional Audio Reference or Video Clip inputs for V2A models). Previewing `.wav` outputs uses `rune::Player::audio` **paused by default** (no autoplay).
- **Post-Video Audio (`VideoGenerate` with `audio.enabled`):**
  1. Video renders first to a sibling temp file (`..<stem>.video_only.mp4`).
  2. `worker/common.py::probe_video_metadata(video_path)` inspects the rendered video via `ffprobe` (with `cv2` / `imageio` / tuning fallback) to obtain exact `(duration_s, fps, frame_count, has_audio)`.
  3. Audio adapters never require the user to enter video duration, fps, or resolution in Simple Audio Tuning — duration and video frames are injected automatically.
  4. `PipelineManager` unloads the video pipeline and clears GPU cache before loading the audio model so video and audio weights never compete for VRAM.

## 3. Compatibility & Gotchas

- **`AudioLDM2Pipeline` on `transformers` 5.x:** `GPT2Model` no longer inherits `GenerationMixin` (and returns `cache` instead of `past_key_values`), and `AudioLDM2Pipeline` / `AudioLDMPipeline` / `MusicLDMPipeline` use legacy `callback` + `callback_steps=1` rather than `callback_on_step_end`. `worker/adapters/audioldm2.py` patches `pipe.language_model._update_model_kwargs_for_generation` automatically and detects `callback` vs `callback_on_step_end` via `inspect.signature`.

## 3. FFmpeg Video + Audio Merging (`mux_video_and_audio`)

- **Replace mode** (default, or when the rendered video has no audio track):
  ```sh
  ffmpeg -y -i video_only.mp4 -i audio_only.wav \
    -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -b:a 192k -movflags +faststart -shortest output.mp4
  ```
- **Mix mode** (when the rendered video already has audio, e.g. `LTX-2` built-in audio + background score):
  Uses `amix=inputs=2:duration=first:dropout_transition=2` with optional `volume=<gain_db>dB` on the generated audio track while keeping `-c:v copy` lossless.

## 4. VRAM, Dtype & Dependency Notes

- **Native Python deps** (installed by `ligma`'s one-click `.venv` installer): `soundfile`, `scipy`, `torchsde` (needed by `StableAudioPipeline`), `librosa` (needed by `AudioLDM2Pipeline` / `MusicLDMPipeline`), `av`, `einops`, `pyyaml`.
- **Optional V2A / Flow packages** (also installed automatically by the one-click `.venv` installer with `--no-deps` + safe runtime deps so modern PyTorch/Transformers/NumPy/Protobuf stay intact): `mmaudio` (`hkchengrex/MMAudio`), `hunyuanvideo_foley` (`Tencent-Hunyuan/HunyuanVideo-Foley` + `descriptinc/audiotools`), and `tangoflux` (`declare-lab/TangoFlux` + `datasets`). Missing packages are caught in Preflight and emit a clear install error without breaking native adapters.
- **Dtype quirks:** `StableAudioPipeline` prefers `float16` or `bfloat16` on CUDA (float32 on CPU); `AudioLDM2Pipeline` works reliably in `float16` on CUDA/MPS and `float32` on CPU; `MusicGen` and `Bark` work cleanly in `float16`/`bfloat16` on GPU and `float32` on CPU.
- **VRAM tiers:** `musicgen-small` / `bark-small` / `audioldm2` run comfortably on 4–8 GB VRAM (or CPU); `stable-audio-open-1.0`, `audioldm2-large`, `musicgen-large`, `mmaudio`, and `tangoflux` fit in 8–12 GB; `HunyuanVideo-Foley` fits in 12–16 GB (or lower with CPU offload).
