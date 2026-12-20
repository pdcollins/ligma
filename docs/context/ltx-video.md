# Lightricks LTX-2 / LTX-2.3 / LTX-2.5 & LTX-Video (`diffusers`)

Distilled inference reference for Lightricks' fast open-weight video and synchronized audio-video models in Hugging Face `diffusers`.

## 1. Repositories & Licenses

| Repo ID | Pipeline Classes | Params / Mode | Frame Rule | Spatial Grid | Audio |
| --- | --- | --- | --- | --- | --- |
| `Lightricks/LTX-2.5-Diffusers` | `LTX2Pipeline` / `LTX2ImageToVideoPipeline` | LTX-2.5 DiT (T2V, I2V, AV) | `8n + 1` (e.g. 49, 97, 121, 161) | 32 px | Native synchronized stereo audio |
| `diffusers/LTX-2.3-Diffusers` | `LTX2Pipeline` / `LTX2ImageToVideoPipeline` | LTX-2.3 DiT (T2V, I2V, AV) | `8n + 1` (e.g. 49, 97, 121) | 32 px | Native synchronized audio |
| `Lightricks/LTX-2` | `LTX2Pipeline` / `LTX2ImageToVideoPipeline` | LTX-2 DiT (T2V, I2V, AV) | `8n + 1` | 32 px | Native synchronized audio |
| `Lightricks/LTX-Video` | `LTXPipeline` / `LTXImageToVideoPipeline` | 2B lightweight DiT (T2V, I2V) | `8n + 1` (e.g. 49, 97, 121) | 32 px | Video only |

## 2. Minimal Verified Diffusers Usage

```python
import torch
from diffusers import LTX2Pipeline, LTX2ImageToVideoPipeline, LTXPipeline, LTXImageToVideoPipeline
from diffusers.pipelines.ltx2.export_utils import encode_video
from diffusers.utils import export_to_video

# LTX-2.x (synchronized video + audio)
pipe = LTX2Pipeline.from_pretrained("Lightricks/LTX-2.5-Diffusers", torch_dtype=torch.bfloat16)
pipe.enable_model_cpu_offload()
video, audio = pipe(
    prompt="A flowing river in a pine forest at golden hour, gentle water rushing over stones.",
    negative_prompt="blurry, distorted, low quality, shaky",
    width=768,
    height=512,
    num_frames=121,
    frame_rate=24.0,
    num_inference_steps=30,
    guidance_scale=3.0,
    output_type="np",
    return_dict=False,
)
encode_video(
    video[0],
    fps=24.0,
    audio=audio[0].float().cpu(),
    audio_sample_rate=pipe.vocoder.config.output_sampling_rate,
    output_path="ltx2_out.mp4",
)

# LTX-Video 2B (lightweight fast video)
vpipe = LTXPipeline.from_pretrained("Lightricks/LTX-Video", torch_dtype=torch.bfloat16)
vpipe.enable_model_cpu_offload()
frames = vpipe(prompt="...", width=768, height=512, num_frames=97, num_inference_steps=30, guidance_scale=3.0).frames[0]
export_to_video(frames, "ltx_video_out.mp4", fps=24)
```

## 3. VRAM, Offload & Spatial/Temporal Alignment

- **LTX-Video (2B):** ~8–12 GB VRAM full GPU; runs easily on 8–12 GB GPUs with `ModelCpu` offload + VAE tiling.
- **LTX-2 / 2.3 / 2.5:** ~24–40 GB BF16 full GPU depending on variant; **12–16 GB GPUs** use `SequentialCpu` / `GroupLeaf` offload + VAE tiling/slicing (and ≥32–48 GB RAM).
- **Spatial grid:** Width and height MUST be multiples of **32 px** (e.g., `768×512`, `704×1280`, `1280×704`, `512×512`).
- **Temporal rule:** `num_frames` MUST satisfy **`8n + 1`** (`25`, `49`, `81`, `97`, `121`, `161` — note `49`, `81`, `121`, `161` are all both `4n+1` and `8n+1`!).
- **Dtype:** `bfloat16` recommended.

## 4. Parameter Rules & Pitfalls

- **T2V vs I2V:** When a `first_frame` (or `reference`) input is provided, `ligma` switches to `LTX2ImageToVideoPipeline.from_pipe(pipe)` (for LTX-2.x) or `LTXImageToVideoPipeline.from_pipe(pipe)` (for LTX-Video) without reloading weights.
- **Audio muxing (`LTX-2.x`):** If `encode_video` is available and `audio` is returned, `ligma` exports synchronized video + audio MP4 (falling back to `export_to_video` if `drop_first_frame=True` trims frames or if `encode_video` fails).
- **Guidance & negative prompt:** Supports `negative_prompt` and `guidance_scale` (`~3.0`, range `1.0–8.0`).
