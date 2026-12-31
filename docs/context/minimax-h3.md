# MiniMax-H3 Local Inference (`diffusers` `ModularPipeline`)

Verified against `MiniMaxAI/MiniMax-H3` and `diffusers.modular_pipelines.minimax_h3` (`diffusers >= 0.44.0.dev0`).

## Repo, License & Dependencies

| Item | Details |
| --- | --- |
| Repo ID | `MiniMaxAI/MiniMax-H3` (community license; check Hugging Face model card) |
| Manifest | `modular_model_index.json` (`MiniMaxH3ModularPipeline` / `MiniMaxH3Blocks`) |
| Packages | `diffusers` (`main` >= 0.44), `transformers` (`Qwen3VLForConditionalGeneration`), `torch`, `accelerate`, `soundfile`, `av` (`PyAV`, needed by `MiniMaxH3VideoReference.from_file` / `MiniMaxH3AudioReference.from_file`) |

## Architecture & Partitioned Workflows

MiniMax-H3 denoises video and **32 kHz stereo audio** jointly in one packed transformer pass. Combined BF16 weights for a single workflow are **~129 GB** (~134 GB on disk): `text_encoder` (Qwen3-VL-32B, **62.1 GB**) + `transformer` / `transformer_ref` (**61.7 GB**) + `vae` (**9.7 GB** FP32 / 4.85 GB BF16) + `audio_vae` (**0.56 GB**). **Always pass `workflow=`** so Diffusers targets only the needed partition, and use **`run_modular_pipeline_staged(...)`** (automatic on Apple Silicon MPS, `StagedUnload`, and hosts with `< 180 GiB` RAM) to load & unload components strictly one stage at a time (`text_encoder` → unload → `vae_encoder` → unload → `transformer`/`transformer_ref` → unload → `decode`), cutting peak memory from **~134 GB → ~70–77 GB**:

| `workflow` | Partition | Inputs | Use Case |
| --- | --- | --- | --- |
| `"t2va"` | `transformer/` (61.7 GB) | `prompt` | Text → Video + synchronized stereo audio |
| `"fl2va"` | `transformer/` (61.7 GB) | `prompt` + `image` and/or `last_image` | First / Last Keyframe → Video + synchronized stereo audio |
| `"ref2va"` | `transformer_ref/` (61.7 GB) | `prompt` + `references=[...]` | Omni-reference (images/videos/audio) → Video + stereo audio, OR audio extraction conditioned on an existing video |

Reference limits in `ref2va` (order is semantic — fixes `<Picture i>`, `<Video k>`, `<Audio j>` labels and rotary clock):
- `MiniMaxH3ImageReference.from_file(path)` — max 9
- `MiniMaxH3VideoReference.from_file(path)` — max 3 (preserves source fps & soundtrack)
- `MiniMaxH3AudioReference.from_file(path)` — max 3 (**cannot be the only reference** — pair with at least one image or video reference)
- Total max: 12 references.

## Constraints & Parameters

- **Guidance-distilled:** Do **NOT** pass `guidance_scale` or `negative_prompt`. Default `num_inference_steps = 50`.
- **Fixed framerate:** **24 fps**.
- **Frame alignment:** Snapped up to **`17 * n + 5`** (`124`, `141`, `158`, `175`, `192`, `209`, `226`, `243`, `260`, `277`, `294`, `311`, `328`, `345`, `362` frames — duration must stay between **5 and 15 seconds**).
- **Resolution:** `height` and `width` must be multiples of **32 px** (default short edge `768`, `canvas_max_pixels = 1032192` ≈ 1 MP; supports up to 2K on workstation GPUs).
- **Outputs:** `videos` (list of PIL/frame sequences), `audio` (`torch.Tensor` of shape `(1, 2, num_samples)` stereo), `sampling_rate` (`32000` Hz).

## Minimal Loading & Offload Pattern

```python
import torch
from diffusers import ComponentsManager, ModularPipeline

manager = ComponentsManager()
manager.enable_auto_cpu_offload(device="cuda")  # omit on >=80 GB VRAM

pipe = ModularPipeline.from_pretrained(
    "MiniMaxAI/MiniMax-H3",
    workflow="t2va",  # "t2va", "fl2va", or "ref2va"
    components_manager=manager,
)
pipe.load_components(dtype=torch.bfloat16)

out = pipe(
    prompt="...",
    height=768,
    width=1280,
    num_frames=124,
    num_inference_steps=50,
    generator=torch.Generator("cpu").manual_seed(42),
    output=["videos", "audio", "sampling_rate"],
)
# out["videos"][0], out["audio"] shape (1, 2, N), out["sampling_rate"] == 32000
```

## Audio-Only Extraction Mode (Post-Video Soundtrack)

When selected in the `Audio` sub-section of another video model (e.g. `Wan 2.2`), ligma runs `workflow="ref2va"` with `MiniMaxH3VideoReference.from_file(rendered_video_path)` (plus any attached `AudioReference` clips), sets `num_frames` to the nearest `17*n + 5` within `[124, 362]` covering the video duration, extracts `out["audio"]` (32 kHz stereo WAV), trims/aligns to the exact video duration, and muxes into the final MP4. Because `ref2va` denoises joint video+audio latents through the 61.7 GB `transformer_ref` partition, warn users on ≤24 GB VRAM to enable CPU offload (`ComponentsManager.enable_auto_cpu_offload`).

## Prompting

For the structured prompt format across `t2va`, `i2va`, `fl2va`, `l2va`, and `ref2va` (`integrated_multimodal_description` / `subject_definitions` / `retention_analysis` / `overall_soundscape` / `non_diegetic_music`, camera vocabulary, and `(S1)` `<d>[Language] ...</d>` dialogue notation), see [minimax-h3-prompting.md](minimax-h3-prompting.md).
