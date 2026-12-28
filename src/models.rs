//! Unified authoritative registry for all supported diffusion, video, audio, and local LLM models.
//!
//! Centralizes repo-ID classification, Diffusers/Transformers pipeline-class mapping, spatial and
//! temporal grid rules, and user-facing model tooltips so `project.rs`, `hf/cache.rs`, `hf/hub.rs`,
//! `hardware.rs`, `prompt_expand/`, and UI dropdowns never drift out of sync.

use crate::hf::cache::{self, CachedFileEntry, LoraMetadata, ModelCategory};
use crate::project::{ModelAdapter, WorkItemKind};

/// Returns true if `repo_id` identifies a native Apple Silicon MLX repository
/// (e.g. `mlx-community/*`, `mflux-community/*`, `argmaxinc/mlx-*`, or `*-mlx-*`).
pub fn is_mlx_repo_id(repo_id: &str) -> bool {
    let lower = repo_id.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    lower.starts_with("mlx-community/")
        || lower.starts_with("mflux-community/")
        || lower.starts_with("argmaxinc/mlx-")
        || lower.contains("/mlx-")
        || lower.contains("/mlx_")
        || lower.contains("-mlx-")
        || lower.contains("_mlx_")
        || lower.ends_with("-mlx")
        || lower.ends_with("_mlx")
}

/// Returns true if `lower` identifies a native `mlx-audio` speech, TTS, voice-cloning,
/// or music model repository (Kokoro, Qwen3-TTS, Dia, Chatterbox, F5-TTS, VoxCPM, MiniMax Music).
pub fn is_mlx_audio_repo(lower: &str) -> bool {
    lower.contains("kokoro")
        || lower.contains("qwen3-tts")
        || lower.contains("qwen3_tts")
        || lower.contains("qwen-tts")
        || lower.contains("f5-tts")
        || lower.contains("f5_tts")
        || lower.contains("chatterbox")
        || lower.contains("indextts")
        || lower.contains("index-tts")
        || lower.contains("dia-1.6b")
        || lower.contains("dia_1.6b")
        || lower.contains("vibevoice")
        || lower.contains("voxcpm")
        || lower.contains("moss-tts")
        || lower.contains("orpheus-tts")
        || lower.contains("csm-1b")
        || lower.contains("minimax-music")
        || lower.contains("minimax_music")
}

/// Returns true if `lower` identifies a `MiniMax-H3` omni-modal video + audio repo.
pub fn is_minimax_h3_repo(lower: &str) -> bool {
    lower.contains("minimax-h3")
        || lower.contains("minimax_h3")
        || lower.contains("minimaxh3")
        || (lower.contains("minimax") && lower.contains("h3"))
}

/// Returns true if `lower` identifies an `LTX-2` / `LTX-2.3` / `LTX-2.5` audio-video repo.
pub fn is_ltx2_repo(lower: &str) -> bool {
    lower.contains("ltx-2") || lower.contains("ltx2") || lower.contains("ltx_2")
}

/// Returns true if `lower` identifies a curated or community video post-processing repository
/// (Spandrel SR upscalers, RIFE VFI weights, CodeFormer/GFPGAN face restorers, YuNet, SeedVR2, FlashVSR).
pub fn is_post_process_repo(lower: &str) -> bool {
    lower.contains("realesrgan")
        || lower.contains("real-esrgan")
        || lower.contains("ultrasharp")
        || lower.contains("clearreality")
        || lower.contains("nomos8k")
        || lower.contains("animevideo")
        || lower.contains("seedvr2")
        || lower.contains("flashvsr")
        || lower.contains("codeformer")
        || lower.contains("gfpgan")
        || lower.contains("face_detection_yunet")
        || lower.contains("face_recognition_sface")
        || lower.contains("insightface")
        || lower.contains("rife-models")
        || lower.contains("practical-rife")
        || lower.contains("safetensored-upscalers")
}

/// Returns true if `lower` identifies an SDXL checkpoint or community fine-tune.
pub fn is_sdxl_repo(lower: &str) -> bool {
    lower.contains("sdxl")
        || lower.contains("realvisxl")
        || lower.contains("juggernaut-xl")
        || lower.contains("juggernautxl")
        || lower.contains("animagine-xl")
        || lower.contains("pony")
        || lower.contains("xl-base")
        || lower.contains("xl-turbo")
        || lower.contains("xl_v")
}

/// Maps a Hugging Face Diffusers `_class_name` (from `model_index.json` / `modular_model_index.json`
/// or `diffusers:<Class>` Hub tag) or Transformers `architectures` / `model_type` (from `config.json`)
/// to a supported `(ModelCategory, ModelAdapter)`.
pub fn adapter_from_pipeline_class(class_name: &str) -> Option<(ModelCategory, ModelAdapter)> {
    let trimmed = class_name.trim();
    let stripped = trimmed
        .strip_prefix("diffusers:")
        .or_else(|| trimmed.strip_prefix("transformers:"))
        .unwrap_or(trimmed);
    let lower = stripped.to_ascii_lowercase();
    match lower.as_str() {
        // Image pipelines
        "flux3modularpipeline"
        | "flux3distilledmodularpipeline"
        | "flux3autoblocks"
        | "flux3distilledautoblocks" => {
            Some((ModelCategory::ImageGeneration, ModelAdapter::Flux3Klein))
        }
        "flux2kleinkvpipeline" | "flux2kleinpipeline" => {
            Some((ModelCategory::ImageGeneration, ModelAdapter::Flux2KleinKv))
        }
        "flux2pipeline" | "flux2img2imgpipeline" => {
            Some((ModelCategory::ImageGeneration, ModelAdapter::Flux2Dev))
        }
        "fluxpipeline"
        | "fluximg2imgpipeline"
        | "fluxkontextpipeline"
        | "fluxfillpipeline"
        | "fluxinpaintpipeline" => Some((ModelCategory::ImageGeneration, ModelAdapter::Flux1)),
        "ideogram46pipeline" => Some((ModelCategory::ImageGeneration, ModelAdapter::Ideogram46)),
        "qwenimageeditpluspipeline" | "qwenimageeditpipeline" => {
            Some((ModelCategory::ImageGeneration, ModelAdapter::QwenImageEdit))
        }
        "qwenimage21pipeline" | "qwenimagepipeline" | "qwenimageimg2imgpipeline" => {
            Some((ModelCategory::ImageGeneration, ModelAdapter::QwenImage))
        }
        "zimagepipeline" | "zimageimg2imgpipeline" => {
            Some((ModelCategory::ImageGeneration, ModelAdapter::ZImage))
        }
        "hidreamimagepipeline" => Some((ModelCategory::ImageGeneration, ModelAdapter::HiDreamI1)),
        "stablediffusion3pipeline"
        | "stablediffusion3img2imgpipeline"
        | "stablediffusion3inpaintpipeline" => {
            Some((ModelCategory::ImageGeneration, ModelAdapter::Sd35))
        }
        "stablediffusionxlpipeline"
        | "stablediffusionxlimg2imgpipeline"
        | "stablediffusionxlinpaintpipeline" => {
            Some((ModelCategory::ImageGeneration, ModelAdapter::Sdxl))
        }
        "stablediffusionpipeline"
        | "stablediffusionimg2imgpipeline"
        | "stablediffusioninpaintpipeline" => {
            Some((ModelCategory::ImageGeneration, ModelAdapter::Sd15))
        }
        // Video pipelines
        "wanimagetovideopipeline" | "wanpipeline" | "wanvacepipeline" => {
            Some((ModelCategory::VideoGeneration, ModelAdapter::Wan22))
        }
        "minimaxh3modularpipeline" | "minimaxh3blocks" => {
            Some((ModelCategory::VideoGeneration, ModelAdapter::MiniMaxH3))
        }
        "ltx2pipeline"
        | "ltx2imagetovideopipeline"
        | "ltxpipeline"
        | "ltximagetovideopipeline"
        | "ltxconditionpipeline" => Some((ModelCategory::VideoGeneration, ModelAdapter::LtxVideo)),
        "hunyuanvideo15pipeline"
        | "hunyuanvideo15imagetovideopipeline"
        | "hunyuanvideopipeline"
        | "hunyuanvideoimagetovideopipeline" => {
            Some((ModelCategory::VideoGeneration, ModelAdapter::HunyuanVideo))
        }
        "cogvideoxpipeline" | "cogvideoximagetovideopipeline" | "cogvideoxvideotovideopipeline" => {
            Some((ModelCategory::VideoGeneration, ModelAdapter::CogVideoX))
        }
        // Audio pipelines & transformers audio models
        "stableaudiopipeline" => Some((ModelCategory::AudioGeneration, ModelAdapter::StableAudio)),
        "audioldm2pipeline" | "audioldmpipeline" | "musicldmpipeline" => {
            Some((ModelCategory::AudioGeneration, ModelAdapter::AudioLdm2))
        }
        "musicgenforconditionalgeneration"
        | "musicgenmelodyforconditionalgeneration"
        | "musicgen"
        | "musicgen_melody" => Some((ModelCategory::AudioGeneration, ModelAdapter::MusicGen)),
        "barkmodel" | "bark" => Some((ModelCategory::AudioGeneration, ModelAdapter::Bark)),
        "kokoro" | "qwen3_tts" | "chatterbox" | "f5_tts" | "dia" | "voxcpm" | "mlx_audio" => {
            Some((ModelCategory::AudioGeneration, ModelAdapter::MlxAudio))
        }
        _ => None,
    }
}

/// Strictly matches a repo ID against ligma's supported image, video, and audio model families
/// (no blind fallback). Used for HF Hub search filtering, cached models without `model_index.json`
/// (GGUF diffusion quants, V2A Foley, `ModularPipeline`), and unified adapter inference.
pub fn detect_supported_repo_id(repo_id: &str) -> Option<(ModelCategory, ModelAdapter)> {
    let lower = repo_id.to_ascii_lowercase();
    if lower.starts_with("mock/") {
        return None;
    }

    // Video Post-Processing (checked before video so `realesr-animevideov3` / `SeedVR2_VideoUpscaler` / `FlashVSR` route cleanly).
    if is_post_process_repo(&lower) {
        return Some((
            ModelCategory::PostProcessing,
            ModelAdapter::VideoPostProcess,
        ));
    }

    // Audio (checked before video so `HunyuanVideo-Foley` routes to Audio).
    if lower.contains("mmaudio") {
        return Some((ModelCategory::AudioGeneration, ModelAdapter::MmAudio));
    }
    if lower.contains("foley") {
        return Some((ModelCategory::AudioGeneration, ModelAdapter::HunyuanFoley));
    }
    if lower.contains("tangoflux") {
        return Some((ModelCategory::AudioGeneration, ModelAdapter::TangoFlux));
    }
    if lower.contains("stable-audio") || lower.contains("stable_audio") {
        return Some((ModelCategory::AudioGeneration, ModelAdapter::StableAudio));
    }
    if lower.contains("audioldm") || lower.contains("musicldm") {
        return Some((ModelCategory::AudioGeneration, ModelAdapter::AudioLdm2));
    }
    if lower.contains("musicgen") {
        return Some((ModelCategory::AudioGeneration, ModelAdapter::MusicGen));
    }
    if lower.contains("suno/bark") || lower.contains("/bark-") || lower.ends_with("/bark") {
        return Some((ModelCategory::AudioGeneration, ModelAdapter::Bark));
    }
    if is_mlx_audio_repo(&lower) {
        return Some((ModelCategory::AudioGeneration, ModelAdapter::MlxAudio));
    }

    // Video
    if is_minimax_h3_repo(&lower) {
        return Some((ModelCategory::VideoGeneration, ModelAdapter::MiniMaxH3));
    }
    if lower.contains("wan2") || lower.contains("wan-ai/wan") {
        return Some((ModelCategory::VideoGeneration, ModelAdapter::Wan22));
    }
    if is_ltx2_repo(&lower) || lower.contains("ltx-video") || lower.contains("ltx_video") {
        return Some((ModelCategory::VideoGeneration, ModelAdapter::LtxVideo));
    }
    if lower.contains("hunyuanvideo") || lower.contains("hunyuan-video") {
        return Some((ModelCategory::VideoGeneration, ModelAdapter::HunyuanVideo));
    }
    if lower.contains("cogvideo") {
        return Some((ModelCategory::VideoGeneration, ModelAdapter::CogVideoX));
    }

    // Image
    if lower.contains("ideogram-4.6")
        || lower.contains("ideogram_4.6")
        || lower.contains("ideogram")
    {
        return Some((ModelCategory::ImageGeneration, ModelAdapter::Ideogram46));
    }
    if lower.contains("qwen-image-edit") || lower.contains("qwen_image_edit") {
        return Some((ModelCategory::ImageGeneration, ModelAdapter::QwenImageEdit));
    }
    if lower.contains("qwen-image") || lower.contains("qwen_image") {
        return Some((ModelCategory::ImageGeneration, ModelAdapter::QwenImage));
    }
    if lower.contains("z-image") || lower.contains("z_image") || lower.contains("zimage") {
        return Some((ModelCategory::ImageGeneration, ModelAdapter::ZImage));
    }
    if lower.contains("hidream") {
        return Some((ModelCategory::ImageGeneration, ModelAdapter::HiDreamI1));
    }
    if lower.contains("flux.3") || lower.contains("flux3") || lower.contains("flux-3") {
        if lower.contains("-pup") || lower.contains("_pup") || lower.contains("action") {
            return None;
        }
        return Some((ModelCategory::ImageGeneration, ModelAdapter::Flux3Klein));
    }
    if lower.contains("flux.2") || lower.contains("flux2") || lower.contains("flux-2") {
        if lower.contains("klein") {
            return Some((ModelCategory::ImageGeneration, ModelAdapter::Flux2KleinKv));
        }
        return Some((ModelCategory::ImageGeneration, ModelAdapter::Flux2Dev));
    }
    if lower.contains("flux.1")
        || lower.contains("flux1")
        || lower.contains("flux-1")
        || lower.contains("kontext")
        || lower.contains("/flux-")
    {
        return Some((ModelCategory::ImageGeneration, ModelAdapter::Flux1));
    }
    if lower.contains("stable-diffusion-3")
        || lower.contains("sd3.5")
        || lower.contains("sd35")
        || lower.contains("sd3-")
    {
        return Some((ModelCategory::ImageGeneration, ModelAdapter::Sd35));
    }
    if is_sdxl_repo(&lower) {
        return Some((ModelCategory::ImageGeneration, ModelAdapter::Sdxl));
    }
    if lower.contains("stable-diffusion-v1")
        || lower.contains("sd-v1")
        || lower.contains("sd1.5")
        || lower.contains("sd15")
        || lower.contains("dreamshaper")
        || lower.contains("realistic_vision")
    {
        return Some((ModelCategory::ImageGeneration, ModelAdapter::Sd15));
    }

    None
}

/// Infers the best audio adapter for a Hugging Face audio (or omni-modal audio-video) repo ID.
pub fn infer_audio_adapter(model_id: &str) -> ModelAdapter {
    let lower = model_id.to_ascii_lowercase();
    if lower.starts_with("mock/") {
        return ModelAdapter::Mock;
    }
    if is_minimax_h3_repo(&lower) {
        return ModelAdapter::MiniMaxH3;
    }
    if is_ltx2_repo(&lower) {
        return ModelAdapter::LtxVideo;
    }
    if let Some((ModelCategory::AudioGeneration, adapter)) = detect_supported_repo_id(model_id) {
        return adapter;
    }
    if lower.contains("bark") {
        return ModelAdapter::Bark;
    }
    ModelAdapter::AudioLdm2
}

/// Infers the best adapter for a Hugging Face repo ID within a work item kind.
pub fn infer_adapter_for_kind(kind: WorkItemKind, model_id: &str) -> ModelAdapter {
    let lower = model_id.to_ascii_lowercase();
    if kind == WorkItemKind::VideoConcat {
        return ModelAdapter::VideoConcat;
    }
    if kind == WorkItemKind::LoraTrain {
        return ModelAdapter::LoraTrain;
    }
    if kind == WorkItemKind::Story {
        return ModelAdapter::Story;
    }
    if kind == WorkItemKind::VideoGenerate && crate::project::is_post_process_sentinel(&lower) {
        return ModelAdapter::VideoPostProcess;
    }
    if lower.starts_with("mock/") {
        return ModelAdapter::Mock;
    }
    if let Some((_, adapter)) = detect_supported_repo_id(model_id)
        && adapter.is_valid_for_kind(kind)
    {
        return adapter;
    }
    // Permissive fallbacks for shorthand user strings (`qwen`, `flux`, `ltx`, `hunyuan`).
    match kind {
        WorkItemKind::VideoConcat => ModelAdapter::VideoConcat,
        WorkItemKind::LoraTrain => ModelAdapter::LoraTrain,
        WorkItemKind::Story => ModelAdapter::Story,
        WorkItemKind::AudioGenerate => infer_audio_adapter(model_id),
        WorkItemKind::VideoGenerate => {
            if lower.contains("ltx") {
                ModelAdapter::LtxVideo
            } else if lower.contains("hunyuan") {
                ModelAdapter::HunyuanVideo
            } else {
                ModelAdapter::Wan22
            }
        }
        WorkItemKind::ImageGenerate | WorkItemKind::CharacterDataset => {
            if lower.contains("qwen") && lower.contains("edit") {
                ModelAdapter::QwenImageEdit
            } else if lower.contains("qwen") {
                ModelAdapter::QwenImage
            } else if lower.contains("flux") {
                ModelAdapter::Flux1
            } else {
                ModelAdapter::Flux2KleinKv
            }
        }
    }
}

/// Returns `true` when the Python worker actually implements 4-bit `bitsandbytes` NF4
/// quantization for `(adapter, model_id)` on NVIDIA CUDA GPUs.
pub fn adapter_supports_bnb_nf4(adapter: ModelAdapter, model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    match adapter {
        ModelAdapter::Flux3Klein
        | ModelAdapter::Flux2Dev
        | ModelAdapter::Flux1
        | ModelAdapter::Ideogram46
        | ModelAdapter::Sd35
        | ModelAdapter::HiDreamI1 => true,
        // HunyuanVideo-1.5 does not use NF4; only v1 does.
        ModelAdapter::HunyuanVideo => !lower.contains("1.5") && !lower.contains("15"),
        ModelAdapter::LoraTrain => {
            matches!(
                lora_train_target_adapter(model_id),
                Some(
                    ModelAdapter::Flux2KleinKv
                        | ModelAdapter::Flux1
                        | ModelAdapter::ZImage
                        | ModelAdapter::QwenImage
                )
            )
        }
        _ => false,
    }
}

/// Required spatial pixel alignment (divisibility grid) for a model adapter.
pub fn spatial_grid_step(adapter: ModelAdapter) -> u32 {
    match adapter {
        ModelAdapter::Ideogram46
        | ModelAdapter::Wan22
        | ModelAdapter::MiniMaxH3
        | ModelAdapter::LtxVideo => 32,
        _ => 16,
    }
}

/// Snaps a pixel dimension to the nearest valid multiple of `spatial_grid_step(adapter)`
/// (minimum `256` px).
pub fn snap_dimension_to_grid(adapter: ModelAdapter, value: u32) -> u32 {
    let grid = spatial_grid_step(adapter);
    let clamped = value.max(256);
    let rem = clamped % grid;
    if rem == 0 {
        clamped
    } else if rem * 2 >= grid {
        clamped + (grid - rem)
    } else {
        (clamped - rem).max(256)
    }
}

/// Snaps a video frame count to the adapter's required temporal grid (`17n+5`, `8n+1`, or `4n+1`).
pub fn snap_video_frames(adapter: ModelAdapter, frames: u32) -> u32 {
    match adapter {
        ModelAdapter::MiniMaxH3 => {
            let clamped = frames.clamp(124, 362);
            let n = ((clamped.saturating_sub(5)) as f32 / 17.0).round() as u32;
            (n * 17 + 5).clamp(124, 362)
        }
        ModelAdapter::LtxVideo => {
            let clamped = frames.clamp(9, 257);
            let n = ((clamped.saturating_sub(1)) as f32 / 8.0).round() as u32;
            (n.max(1) * 8 + 1).clamp(9, 257)
        }
        ModelAdapter::Wan22 | ModelAdapter::HunyuanVideo | ModelAdapter::CogVideoX => {
            let clamped = frames.clamp(9, 241);
            let n = ((clamped.saturating_sub(1)) as f32 / 4.0).round() as u32;
            (n.max(1) * 4 + 1).clamp(9, 241)
        }
        _ => frames.max(1),
    }
}

/// Human-readable tooltip explaining a model option in Simple Tuning / Audio Tuning dropdowns.
pub fn model_option_tooltip(repo_id: &str, size_bytes: u64) -> String {
    let lower = repo_id.to_ascii_lowercase();
    let size = if size_bytes > 0 {
        format!(" ({})", cache::format_bytes(size_bytes))
    } else {
        String::new()
    };
    if crate::project::is_post_process_sentinel(&lower) {
        return "Video Post-Process: standalone upscaling (Spandrel / Classical / Experimental Diffusion VSR), RIFE frame interpolation & slow-mo, CodeFormer/GFPGAN face restoration, deflicker, stabilization, color/LUT grading, film grain, and encoding.".to_owned();
    }
    if is_post_process_repo(&lower) {
        return format!(
            "Video Post-Processing checkpoint `{repo_id}`{size}: used by Video Post-Process work items for upscaling, frame interpolation, or face restoration."
        );
    }
    if is_minimax_h3_repo(&lower) {
        return format!(
            "MiniMax-H3{size} — Omni-modal Video + 32 kHz stereo Audio (t2va / fl2va / ref2va, 17n+5 frames @ 24 fps, guidance-distilled). Usable for both Video generation and post-video Audio extraction."
        );
    }
    if lower.contains("ideogram") {
        format!(
            "Ideogram 4.6{size}: typography, structured JSON layout prompts, and surgical multi-turn edits. Auto-selects Ideogram 4.6 pipeline."
        )
    } else if lower.contains("qwen") && lower.contains("edit") {
        format!(
            "Qwen-Image-Edit{size}: instruction-driven image editing using True CFG Scale (~4.0) + Negative Prompt. Auto-selects Qwen-Image-Edit pipeline."
        )
    } else if lower.contains("qwen") && lower.contains("image") {
        format!(
            "Qwen-Image / 2.1{size}: photorealistic T2I, bilingual typography, and unified multi-reference editing (2.1). Auto-selects Qwen-Image pipeline."
        )
    } else if lower.contains("z-image") || lower.contains("z_image") || lower.contains("zimage") {
        format!(
            "Z-Image / Turbo{size}: compact 6B Apache 2.0 single-stream DiT for fast 8-step photorealism, bilingual text, and img2img. Auto-selects Z-Image pipeline."
        )
    } else if lower.contains("hidream") {
        format!(
            "HiDream-I1{size}: 17B MIT-licensed sparse DiT with Llama-3.1 + T5 + CLIP encoders (Full/Dev/Fast). Auto-selects HiDream-I1 pipeline."
        )
    } else if lower.contains("stable-diffusion-3")
        || lower.contains("sd3.5")
        || lower.contains("sd35")
    {
        format!(
            "Stable Diffusion 3.5{size}: MMDiT-X image generation (Large / Large-Turbo / Medium) with negative prompts, flow shift, LoRA, and img2img. Auto-selects SD 3.5 pipeline."
        )
    } else if is_sdxl_repo(&lower) {
        format!(
            "Stable Diffusion XL (SDXL){size}: fast, low-VRAM T2I/img2img with huge community checkpoint & LoRA ecosystem, negative prompts, and schedulers. Auto-selects SDXL pipeline."
        )
    } else if lower.contains("stable-diffusion-v1")
        || lower.contains("sd1.5")
        || lower.contains("sd15")
    {
        format!(
            "Stable Diffusion 1.5{size}: classic ultra-lightweight T2I/img2img (4–6 GB VRAM) with negative prompts, schedulers, and LoRAs. Auto-selects SD 1.5 pipeline."
        )
    } else if (lower.contains("flux.3") || lower.contains("flux3") || lower.contains("flux-3"))
        && !lower.contains("-pup")
        && !lower.contains("_pup")
        && !lower.contains("action")
    {
        if lower.contains("base") {
            format!(
                "FLUX.3 Image Klein Base{size}: undistilled 5.6B DiT + Qwen3-VL-4B (50 steps, CFG 3.5, up to 10 references, bbox layout, LoRA & native Apple Silicon MLX). Auto-selects FLUX.3 pipeline."
            )
        } else {
            format!(
                "FLUX.3 Image Klein{size}: 16-step distilled 5.6B DiT + Qwen3-VL-4B for T2I, 10-ref editing, typography, bbox layout, LoRA & native Apple Silicon MLX. Auto-selects FLUX.3 pipeline."
            )
        }
    } else if lower.contains("flux.2") || lower.contains("flux2") || lower.contains("flux-2") {
        if lower.contains("klein") {
            format!(
                "FLUX.2-klein{size}: 4–8 step distilled image generation & multi-ref editing (no negative prompt needed). Auto-selects FLUX.2-klein pipeline."
            )
        } else {
            format!(
                "FLUX.2-dev{size}: 32B flagship rectified-flow DiT + Mistral 3 text encoder (4-bit NF4 recommended on <=24 GB VRAM). Auto-selects FLUX.2-dev pipeline."
            )
        }
    } else if lower.contains("flux") {
        if lower.contains("kontext") {
            format!(
                "FLUX.1-Kontext{size}: 12B in-context surgical image editing preserving identity, pose, and lighting. Auto-selects FLUX.1 Kontext pipeline."
            )
        } else {
            format!(
                "FLUX.1 (dev / schnell){size}: 12B rectified-flow T2I & img2img with LoRA and 4-bit NF4 support. Auto-selects FLUX.1 pipeline."
            )
        }
    } else if lower.contains("ltx") {
        format!(
            "Lightricks LTX-2 / LTX-Video{size}: fast T2V/I2V generation (8n+1 frames, 32 px grid); LTX-2.x also synthesizes synchronized audio. Auto-selects LTX pipeline."
        )
    } else if lower.contains("hunyuan") && !lower.contains("foley") {
        format!(
            "Tencent HunyuanVideo{size}: high-realism T2V/I2V video generation (4n+1 frames, 480p/720p, VAE tiling). Auto-selects HunyuanVideo pipeline."
        )
    } else if lower.contains("cogvideo") {
        format!(
            "CogVideoX / 1.5{size}: prompt-faithful 2B/5B T2V & I2V video generation (4n+1 frames, consumer-GPU friendly). Auto-selects CogVideoX pipeline."
        )
    } else if lower.contains("wan") {
        format!(
            "Wan Video{size}: high-fidelity T2V/I2V/FLF2V video generation (4n+1 frames, FP32 VAE, negative prompts). Auto-selects Wan 2.2 pipeline."
        )
    } else if lower.starts_with("mock/") {
        "Offline deterministic mock generator for testing queue execution, chaining, and error handling without a GPU.".to_owned()
    } else if lower.contains("mmaudio") {
        format!(
            "MMAudio{size}: Video-to-Audio Foley model conditioned directly on rendered video frames (44.1 kHz, requires `mmaudio` package)."
        )
    } else if lower.contains("foley") {
        format!(
            "HunyuanVideo-Foley{size}: Tencent 48 kHz Video-to-Audio Foley model conditioned on rendered video frames."
        )
    } else if lower.contains("stable-audio") || lower.contains("stable_audio") {
        format!(
            "Stable Audio Open{size}: 44.1 kHz stereo SFX, ambience & instrumentals via diffusers StableAudioPipeline."
        )
    } else if lower.contains("audioldm") || lower.contains("musicldm") {
        format!(
            "AudioLDM 2 / MusicLDM{size}: Ungated 16 kHz text-to-audio / music diffusion pipeline via diffusers."
        )
    } else if lower.contains("musicgen") {
        format!(
            "Meta MusicGen{size}: Ungated 32 kHz mono/stereo instrumental music composer via transformers (supports melody references on `-melody`)."
        )
    } else if lower.contains("tangoflux") {
        format!("TangoFlux{size}: Fast 44.1 kHz stereo rectified-flow SFX & soundscape generator.")
    } else if lower.contains("bark") {
        format!(
            "Suno Bark{size}: Ungated expressive speech, narration & vocal cues via transformers with speaker presets."
        )
    } else if is_mlx_audio_repo(&lower) {
        format!(
            "MLX Audio{size}: Apple Silicon native speech/TTS, voice cloning, or music via `mlx-audio` (Kokoro, Qwen3-TTS, Dia, Chatterbox, F5-TTS, MiniMax Music)."
        )
    } else {
        format!(
            "Model `{repo_id}`{size}. ligma automatically selects the matching Python diffusion pipeline."
        )
    }
}

/// Returns true if `(adapter, model_id)` supports Diffusers PEFT LoRA loading.
/// Verified against `diffusers` pipelines (`HunyuanVideo15Pipeline` and audio/concat pipelines
/// do not implement `load_lora_weights`).
pub fn adapter_supports_lora(adapter: ModelAdapter, model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    match adapter {
        ModelAdapter::Flux3Klein
        | ModelAdapter::Flux2KleinKv
        | ModelAdapter::Flux2Dev
        | ModelAdapter::Flux1
        | ModelAdapter::Ideogram46
        | ModelAdapter::QwenImageEdit
        | ModelAdapter::QwenImage
        | ModelAdapter::ZImage
        | ModelAdapter::Sdxl
        | ModelAdapter::Sd35
        | ModelAdapter::Sd15
        | ModelAdapter::HiDreamI1
        | ModelAdapter::Wan22
        | ModelAdapter::MiniMaxH3
        | ModelAdapter::LtxVideo
        | ModelAdapter::CogVideoX => true,
        ModelAdapter::HunyuanVideo => !(lower.contains("1.5") || lower.contains("1_5")),
        ModelAdapter::StableAudio
        | ModelAdapter::AudioLdm2
        | ModelAdapter::MusicGen
        | ModelAdapter::MmAudio
        | ModelAdapter::HunyuanFoley
        | ModelAdapter::TangoFlux
        | ModelAdapter::Bark
        | ModelAdapter::MlxAudio
        | ModelAdapter::VideoConcat
        | ModelAdapter::VideoPostProcess
        | ModelAdapter::LoraTrain
        | ModelAdapter::Story
        | ModelAdapter::Mock => false,
    }
}

/// Returns the target inference `ModelAdapter` supported by ligma's built-in `+LoRA` trainer
/// for `model_id`, or `None` if LoRA training is not yet implemented for that model family.
/// Supports `FLUX.2-klein`, `FLUX.1` (`dev`/`schnell`/`Kontext`), `Z-Image`, `Qwen-Image`, and `SDXL`.
pub fn lora_train_target_adapter(model_id: &str) -> Option<ModelAdapter> {
    let trimmed = model_id.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("mock/") {
        return Some(ModelAdapter::Mock);
    }
    if lower.contains("gguf") || is_mlx_repo_id(trimmed) {
        return None;
    }
    match detect_supported_repo_id(trimmed) {
        Some((_, ModelAdapter::QwenImage)) if lower.contains("2.1") || lower.contains("2_1") => {
            None
        }
        Some((
            _,
            adapter @ (ModelAdapter::Flux2KleinKv
            | ModelAdapter::Flux1
            | ModelAdapter::ZImage
            | ModelAdapter::QwenImage
            | ModelAdapter::Sdxl),
        )) => Some(adapter),
        _ => None,
    }
}

/// Human-readable LoRA training architecture badge for the `+ LoRA` form header.
pub fn lora_train_family_label(model_id: &str) -> &'static str {
    match lora_train_target_adapter(model_id) {
        Some(ModelAdapter::Flux2KleinKv) => "FLUX.2-klein",
        Some(ModelAdapter::Flux1) => "FLUX.1",
        Some(ModelAdapter::ZImage) => "Z-Image",
        Some(ModelAdapter::QwenImage) => "Qwen-Image",
        Some(ModelAdapter::Sdxl) => "SDXL",
        Some(ModelAdapter::Mock) => "Mock",
        _ => "Unsupported",
    }
}

/// Reference-image conditioning strength of an image model for Character Consistency synthesis.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReferenceSupport {
    /// Natively accepts multiple reference images (`[Hero, Anchor1, ...]`) in joint attention.
    MultiRef,
    /// Purpose-built single-reference contextual editing (`FLUX.1-Kontext`).
    SingleRef,
    /// Generic img2img fallback (weaker identity retention across major angle/scene shifts).
    Img2ImgOnly,
}

impl ReferenceSupport {
    pub fn badge(self) -> &'static str {
        match self {
            Self::MultiRef => "Multi-Ref",
            Self::SingleRef => "Single-Ref",
            Self::Img2ImgOnly => "Img2Img",
        }
    }

    pub fn tooltip(self) -> &'static str {
        match self {
            Self::MultiRef => {
                "Natively conditions on multiple reference images (Hero + promoted Stage 1 anchors) for strongest 3D character consistency."
            }
            Self::SingleRef => {
                "Contextual single-reference editor — automatically routes each Stage 2 shot to the closest-angle Stage 1 anchor."
            }
            Self::Img2ImgOnly => {
                "Generic img2img model — for best character consistency across poses and scenes, prefer FLUX.2-klein, Qwen-Image-Edit, FLUX.1-Kontext, FLUX.2-dev, or Ideogram 4.6."
            }
        }
    }
}

/// Classifies how well `(adapter, model_id)` supports reference-guided character consistency.
pub fn character_reference_support(adapter: ModelAdapter, model_id: &str) -> ReferenceSupport {
    let lower = model_id.to_ascii_lowercase();
    match adapter {
        ModelAdapter::Flux3Klein
        | ModelAdapter::Flux2KleinKv
        | ModelAdapter::Flux2Dev
        | ModelAdapter::QwenImageEdit
        | ModelAdapter::Ideogram46 => ReferenceSupport::MultiRef,
        ModelAdapter::QwenImage if lower.contains("2.1") || lower.contains("2_1") => {
            ReferenceSupport::MultiRef
        }
        ModelAdapter::Flux1 if lower.contains("kontext") => ReferenceSupport::SingleRef,
        ModelAdapter::Mock => ReferenceSupport::MultiRef,
        _ => ReferenceSupport::Img2ImgOnly,
    }
}

/// Ranking score (lower is better) for recommending cached models inside `+ Character` (`CHAR`).
pub fn character_model_priority(model: &cache::CachedModel) -> Option<u8> {
    if model.incomplete || !model.supported {
        return None;
    }
    let adapter = model
        .detected_adapter
        .or_else(|| detect_supported_repo_id(&model.repo_id).map(|(_, a)| a))?;
    if !adapter.is_valid_for_kind(WorkItemKind::CharacterDataset) {
        return None;
    }
    let lower = model.repo_id.to_ascii_lowercase();
    match adapter {
        ModelAdapter::Flux3Klein => Some(0),
        ModelAdapter::Flux2KleinKv if lower.contains("kv") => Some(1),
        ModelAdapter::QwenImageEdit => Some(2),
        ModelAdapter::Flux2KleinKv => Some(3),
        ModelAdapter::QwenImage if lower.contains("2.1") || lower.contains("2_1") => Some(4),
        ModelAdapter::Flux1 if lower.contains("kontext") => Some(5),
        ModelAdapter::Flux2Dev => Some(6),
        ModelAdapter::Ideogram46 => Some(7),
        _ => Some(10),
    }
}

/// Returns true when a cached Hugging Face model can be selected as the base checkpoint
/// for a `WorkItemKind::LoraTrain` work item.
pub fn is_lora_trainable_model(model: &cache::CachedModel) -> bool {
    if model.incomplete
        || !model.supported
        || !model.gguf_variants.is_empty()
        || is_mlx_repo_id(&model.repo_id)
    {
        return false;
    }
    lora_train_target_adapter(&model.repo_id).is_some()
}

/// Returns true when `model_id` appears to be a step-distilled checkpoint rather than an
/// undistilled base model (e.g. `FLUX.2-klein-9b-kv` or `FLUX.2-klein-9B` vs `FLUX.2-klein-base-9B`).
/// Training LoRAs on undistilled base checkpoints yields much better stability and still loads
/// cleanly on the fast distilled variant at inference time.
pub fn is_lora_train_distilled_checkpoint(model_id: &str) -> bool {
    let lower = model_id.to_ascii_lowercase();
    if lower.starts_with("mock/") || lower.is_empty() {
        return false;
    }
    if lower.contains("flux") && lower.contains("klein") {
        return !lower.contains("base");
    }
    lower.contains("schnell") || lower.contains("turbo") || lower.contains("kv")
}

/// Extracts a size/architecture sub-variant constraint when a model family has incompatible
/// hidden dimensions across checkpoints (e.g. `FLUX.2-klein 9B` vs `4B`, `Wan 2.2 5B` vs `14B`,
/// `SD 3.5 Medium` vs `Large`).
pub fn model_architecture_variant(adapter: ModelAdapter, text: &str) -> Option<&'static str> {
    let lower = text.to_ascii_lowercase();
    match adapter {
        ModelAdapter::Flux2KleinKv => {
            let has_9b = has_arch_token(&lower, "9b");
            let has_4b = has_arch_token(&lower, "4b");
            if has_9b && !has_4b {
                Some("klein-9b")
            } else if has_4b && !has_9b {
                Some("klein-4b")
            } else {
                None
            }
        }
        ModelAdapter::Wan22 => {
            let has_14b = lower.contains("a14b") || has_arch_token(&lower, "14b");
            let has_5b = has_arch_token(&lower, "5b") || lower.contains("ti2v");
            if has_14b && !has_5b {
                Some("wan-14b")
            } else if has_5b && !has_14b {
                Some("wan-5b")
            } else {
                None
            }
        }
        ModelAdapter::Sd35 => {
            let has_med = lower.contains("medium");
            let has_large = lower.contains("large");
            if has_med && !has_large {
                Some("sd35-medium")
            } else if has_large && !has_med {
                Some("sd35-large")
            } else {
                None
            }
        }
        ModelAdapter::LtxVideo => {
            if is_ltx2_repo(&lower) {
                Some("ltx-2")
            } else if lower.contains("ltx-video") || lower.contains("ltx_video") {
                Some("ltx-1")
            } else {
                None
            }
        }
        _ => None,
    }
}

fn has_arch_token(lower: &str, token: &str) -> bool {
    let bytes = lower.as_bytes();
    let mut start = 0;
    while let Some(rel) = lower[start..].find(token) {
        let idx = start + rel;
        let end = idx + token.len();
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// Human-readable label for a LoRA's target adapter and optional sub-variant.
pub fn format_lora_target_label(adapter: ModelAdapter, variant: Option<&str>) -> String {
    match variant {
        Some("klein-9b") => "FLUX.2-klein 9B".to_owned(),
        Some("klein-4b") => "FLUX.2-klein 4B".to_owned(),
        Some("wan-5b") => "Wan 2.2 5B".to_owned(),
        Some("wan-14b") => "Wan 2.2 14B".to_owned(),
        Some("sd35-medium") => "SD 3.5 Medium".to_owned(),
        Some("sd35-large") => "SD 3.5 Large".to_owned(),
        Some("ltx-2") => "LTX-2".to_owned(),
        Some("ltx-1") => "LTX-Video".to_owned(),
        _ => adapter.label().to_owned(),
    }
}

/// Detects a LoRA's target base model adapter, sub-variant, and whether ligma supports it.
/// Inspects explicit `base_models` first, then safetensors header metadata, then repo ID / tags.
pub fn detect_lora_target(
    base_models: &[String],
    repo_id: &str,
    tags: &[String],
    safetensors_arch: Option<&str>,
    trigger_words: Vec<String>,
    weight_files: Vec<CachedFileEntry>,
) -> (LoraMetadata, bool) {
    // 1. Authoritative `base_model` declarations from HF cardData, tags, or adapter_config.json.
    for bm in base_models {
        if let Some((_, adapter)) = detect_supported_repo_id(bm) {
            let variant = model_architecture_variant(adapter, bm)
                .or_else(|| model_architecture_variant(adapter, repo_id))
                .map(str::to_owned);
            let supported = adapter_supports_lora(adapter, bm);
            let target_label = if supported {
                format_lora_target_label(adapter, variant.as_deref())
            } else {
                format!("{} (no LoRA)", adapter.label())
            };
            return (
                LoraMetadata {
                    base_models: base_models.to_vec(),
                    target_adapter: if supported { Some(adapter) } else { None },
                    target_variant: variant,
                    target_label,
                    trigger_words,
                    weight_files,
                },
                supported,
            );
        }
    }

    // If explicit base_model(s) were declared and none matched a supported diffusion/video model
    // (e.g., AuraFlow, Kolors, PixArt, Qwen3 LLM PEFT), mark explicitly unsupported!
    if let Some(first_bm) = base_models.first() {
        let short = first_bm.rsplit('/').next().unwrap_or(first_bm);
        return (
            LoraMetadata {
                base_models: base_models.to_vec(),
                target_adapter: None,
                target_variant: None,
                target_label: short.to_owned(),
                trigger_words,
                weight_files,
            },
            false,
        );
    }

    // 2. Safetensors metadata header (`ss_base_model_version` / `modelspec.architecture`).
    if let Some(arch) = safetensors_arch {
        if let Some((adapter, variant)) = detect_adapter_from_hint(arch) {
            let variant = variant
                .or_else(|| model_architecture_variant(adapter, repo_id))
                .map(str::to_owned);
            let supported = adapter_supports_lora(adapter, arch);
            let target_label = if supported {
                format_lora_target_label(adapter, variant.as_deref())
            } else {
                format!("{} (no LoRA)", adapter.label())
            };
            return (
                LoraMetadata {
                    base_models: base_models.to_vec(),
                    target_adapter: if supported { Some(adapter) } else { None },
                    target_variant: variant,
                    target_label,
                    trigger_words,
                    weight_files,
                },
                supported,
            );
        }
        let short = arch.rsplit('/').next().unwrap_or(arch).trim();
        if !short.is_empty() {
            return (
                LoraMetadata {
                    base_models: base_models.to_vec(),
                    target_adapter: None,
                    target_variant: None,
                    target_label: short.to_owned(),
                    trigger_words,
                    weight_files,
                },
                false,
            );
        }
    }

    // 3. Repo ID + tags fallback (for community LoRAs missing `base_model` frontmatter).
    if let Some((_, adapter)) = detect_supported_repo_id(repo_id) {
        let supported = adapter_supports_lora(adapter, repo_id);
        let variant = model_architecture_variant(adapter, repo_id).map(str::to_owned);
        let target_label = if supported {
            format_lora_target_label(adapter, variant.as_deref())
        } else {
            format!("{} (no LoRA)", adapter.label())
        };
        return (
            LoraMetadata {
                base_models: base_models.to_vec(),
                target_adapter: if supported { Some(adapter) } else { None },
                target_variant: variant,
                target_label,
                trigger_words,
                weight_files,
            },
            supported,
        );
    }

    let joined_tags = tags.join(" ");
    if let Some((adapter, variant)) = detect_adapter_from_hint(&joined_tags) {
        let variant = variant
            .or_else(|| model_architecture_variant(adapter, repo_id))
            .map(str::to_owned);
        let supported = adapter_supports_lora(adapter, &joined_tags);
        let target_label = if supported {
            format_lora_target_label(adapter, variant.as_deref())
        } else {
            format!("{} (no LoRA)", adapter.label())
        };
        return (
            LoraMetadata {
                base_models: base_models.to_vec(),
                target_adapter: if supported { Some(adapter) } else { None },
                target_variant: variant,
                target_label,
                trigger_words,
                weight_files,
            },
            supported,
        );
    }

    (
        LoraMetadata {
            base_models: base_models.to_vec(),
            target_adapter: None,
            target_variant: None,
            target_label: "Unknown base model".to_owned(),
            trigger_words,
            weight_files,
        },
        false,
    )
}

fn detect_adapter_from_hint(text: &str) -> Option<(ModelAdapter, Option<&'static str>)> {
    let lower = text.to_ascii_lowercase();
    if let Some((_, adapter)) = detect_supported_repo_id(text) {
        let variant = model_architecture_variant(adapter, text);
        return Some((adapter, variant));
    }
    if lower.contains("flux") {
        if lower.contains("flux3") || lower.contains("flux.3") || lower.contains("flux-3") {
            if lower.contains("-pup") || lower.contains("_pup") || lower.contains("action") {
                return None;
            }
            return Some((ModelAdapter::Flux3Klein, None));
        }
        if lower.contains("klein") {
            let v = model_architecture_variant(ModelAdapter::Flux2KleinKv, &lower);
            return Some((ModelAdapter::Flux2KleinKv, v));
        }
        if lower.contains("flux2") || lower.contains("flux.2") || lower.contains("flux-2") {
            return Some((ModelAdapter::Flux2Dev, None));
        }
        return Some((ModelAdapter::Flux1, None));
    }
    if lower.contains("stable-diffusion-xl") || lower.contains("sdxl") {
        return Some((ModelAdapter::Sdxl, None));
    }
    if lower.contains("sd3") || lower.contains("stable-diffusion-3") {
        let v = model_architecture_variant(ModelAdapter::Sd35, &lower);
        return Some((ModelAdapter::Sd35, v));
    }
    if lower.contains("sd_v1") || lower.contains("sd-1.5") || lower.contains("stable-diffusion-v1")
    {
        return Some((ModelAdapter::Sd15, None));
    }
    None
}

/// Returns true when `lora` can be loaded onto `(adapter, model_id)` without architecture mismatch.
pub fn is_lora_compatible_with_model(
    lora: &LoraMetadata,
    adapter: ModelAdapter,
    model_id: &str,
) -> bool {
    if !adapter_supports_lora(adapter, model_id) {
        return false;
    }
    if lora.target_adapter != Some(adapter) {
        return false;
    }
    if let (Some(lora_var), Some(model_var)) = (
        lora.target_variant.as_deref(),
        model_architecture_variant(adapter, model_id),
    ) && lora_var != model_var
    {
        return false;
    }
    true
}

/// Short Hub search prefix hint when clicking "Browse LoRAs" for a given adapter & model ID.
pub fn lora_search_hint_for_model(adapter: ModelAdapter, model_id: &str) -> String {
    match adapter {
        ModelAdapter::Flux3Klein => "flux-3-image-klein".to_owned(),
        ModelAdapter::Flux2KleinKv => match model_architecture_variant(adapter, model_id) {
            Some("klein-4b") => "FLUX.2-klein-4B".to_owned(),
            _ => "FLUX.2-klein-9B".to_owned(),
        },
        ModelAdapter::Flux2Dev => "FLUX.2-dev".to_owned(),
        ModelAdapter::Flux1 => {
            if model_id.to_ascii_lowercase().contains("kontext") {
                "FLUX.1-Kontext".to_owned()
            } else {
                "FLUX.1".to_owned()
            }
        }
        ModelAdapter::Ideogram46 => "Ideogram-4.6".to_owned(),
        ModelAdapter::QwenImageEdit => "Qwen-Image-Edit".to_owned(),
        ModelAdapter::QwenImage => "Qwen-Image".to_owned(),
        ModelAdapter::ZImage => "Z-Image".to_owned(),
        ModelAdapter::Sdxl => "SDXL".to_owned(),
        ModelAdapter::Sd35 => "SD3.5".to_owned(),
        ModelAdapter::Sd15 => "SD1.5".to_owned(),
        ModelAdapter::HiDreamI1 => "HiDream-I1".to_owned(),
        ModelAdapter::Wan22 => "Wan2.2".to_owned(),
        ModelAdapter::MiniMaxH3 => "MiniMax-H3".to_owned(),
        ModelAdapter::LtxVideo => {
            if is_ltx2_repo(&model_id.to_ascii_lowercase()) {
                "LTX-2".to_owned()
            } else {
                "LTX-Video".to_owned()
            }
        }
        ModelAdapter::HunyuanVideo => "HunyuanVideo".to_owned(),
        ModelAdapter::CogVideoX => "CogVideoX".to_owned(),
        _ => adapter.label().to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unifies_ltx2_and_pony_sdxl_detection() {
        assert_eq!(
            detect_supported_repo_id("Lightricks/LTX_2_2B"),
            Some((ModelCategory::VideoGeneration, ModelAdapter::LtxVideo))
        );
        assert!(is_ltx2_repo("lightricks/ltx_2_2b"));
        assert_eq!(
            detect_supported_repo_id("org/Pony-V6-XL"),
            Some((ModelCategory::ImageGeneration, ModelAdapter::Sdxl))
        );
        assert_eq!(
            detect_supported_repo_id("org/CustomModel_XL_v2"),
            Some((ModelCategory::ImageGeneration, ModelAdapter::Sdxl))
        );
    }

    #[test]
    fn detects_flux3_image_klein_and_excludes_pup_and_action() {
        for repo in [
            "black-forest-labs/flux-3-image-klein",
            "black-forest-labs/flux-3-image-klein-base",
            "mflux-community/flux-3-image-klein-mflux-q8",
            "unsloth/flux-3-image-klein-GGUF",
            "unsloth/flux-3-image-klein-FP8",
        ] {
            assert_eq!(
                detect_supported_repo_id(repo),
                Some((ModelCategory::ImageGeneration, ModelAdapter::Flux3Klein)),
                "expected Flux3Klein for {repo}"
            );
        }
        assert_eq!(
            detect_supported_repo_id("black-forest-labs/flux-3-image-klein-pup"),
            None
        );
        assert_eq!(
            detect_supported_repo_id("black-forest-labs/flux-3-action-so101"),
            None
        );
        assert_eq!(
            adapter_from_pipeline_class("Flux3DistilledModularPipeline"),
            Some((ModelCategory::ImageGeneration, ModelAdapter::Flux3Klein))
        );
        assert_eq!(
            adapter_from_pipeline_class("Flux3ModularPipeline"),
            Some((ModelCategory::ImageGeneration, ModelAdapter::Flux3Klein))
        );
        let (f3_lora, f3_sup) = detect_lora_target(
            &["black-forest-labs/flux-3-image-klein".to_owned()],
            "ausboss/FLUX-3-Image-Klein-Outpaint-LoRA",
            &["lora".to_owned()],
            None,
            Vec::new(),
            Vec::new(),
        );
        assert!(f3_sup);
        assert_eq!(f3_lora.target_adapter, Some(ModelAdapter::Flux3Klein));
        assert!(is_lora_compatible_with_model(
            &f3_lora,
            ModelAdapter::Flux3Klein,
            "black-forest-labs/flux-3-image-klein"
        ));
        assert!(!is_lora_compatible_with_model(
            &f3_lora,
            ModelAdapter::Flux2KleinKv,
            "black-forest-labs/FLUX.2-klein-9b-kv"
        ));
    }

    #[test]
    fn snaps_spatial_and_temporal_grids() {
        assert_eq!(snap_dimension_to_grid(ModelAdapter::Ideogram46, 1000), 992);
        assert_eq!(snap_dimension_to_grid(ModelAdapter::Ideogram46, 1008), 1024);
        assert_eq!(snap_dimension_to_grid(ModelAdapter::Sdxl, 1000), 1008);
        assert_eq!(snap_video_frames(ModelAdapter::MiniMaxH3, 121), 124);
        assert_eq!(snap_video_frames(ModelAdapter::LtxVideo, 120), 121);
        assert_eq!(snap_video_frames(ModelAdapter::Wan22, 80), 81);
    }

    #[test]
    fn lora_target_detection_and_variant_compatibility() {
        let (klein9b, sup9b) = detect_lora_target(
            &["black-forest-labs/FLUX.2-klein-9B".to_owned()],
            "studio/watercolor-lora",
            &["lora".to_owned()],
            None,
            vec!["wtrclr style".to_owned()],
            Vec::new(),
        );
        assert!(sup9b);
        assert_eq!(klein9b.target_adapter, Some(ModelAdapter::Flux2KleinKv));
        assert_eq!(klein9b.target_variant.as_deref(), Some("klein-9b"));
        assert_eq!(klein9b.target_label, "FLUX.2-klein 9B");
        // Compatible with 9b-kv and base-9B, NOT with 4B or FLUX.1!
        assert!(is_lora_compatible_with_model(
            &klein9b,
            ModelAdapter::Flux2KleinKv,
            "black-forest-labs/FLUX.2-klein-9b-kv"
        ));
        assert!(is_lora_compatible_with_model(
            &klein9b,
            ModelAdapter::Flux2KleinKv,
            "black-forest-labs/FLUX.2-klein-base-9B"
        ));
        assert!(!is_lora_compatible_with_model(
            &klein9b,
            ModelAdapter::Flux2KleinKv,
            "black-forest-labs/FLUX.2-klein-4B"
        ));
        assert!(!is_lora_compatible_with_model(
            &klein9b,
            ModelAdapter::Flux1,
            "black-forest-labs/FLUX.1-dev"
        ));

        // Unsupported base model (AuraFlow, HunyuanVideo-1.5, Stable Audio) marked unsupported
        let (auraflow, sup_af) = detect_lora_target(
            &["fal/AuraFlow-v0.3".to_owned()],
            "user/auraflow-lora",
            &["lora".to_owned()],
            None,
            Vec::new(),
            Vec::new(),
        );
        assert!(!sup_af);
        assert_eq!(auraflow.target_adapter, None);
        assert_eq!(auraflow.target_label, "AuraFlow-v0.3");

        let (_, sup_hv15) = detect_lora_target(
            &["hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v".to_owned()],
            "user/hv15-lora",
            &["lora".to_owned()],
            None,
            Vec::new(),
            Vec::new(),
        );
        assert!(!sup_hv15);

        let (wan14b, sup_wan) = detect_lora_target(
            &["Wan-AI/Wan2.2-I2V-A14B-Diffusers".to_owned()],
            "user/wan-cinematic-lora",
            &["lora".to_owned()],
            None,
            Vec::new(),
            Vec::new(),
        );
        assert!(sup_wan);
        assert!(is_lora_compatible_with_model(
            &wan14b,
            ModelAdapter::Wan22,
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers"
        ));
        assert!(!is_lora_compatible_with_model(
            &wan14b,
            ModelAdapter::Wan22,
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
        ));
    }
}
