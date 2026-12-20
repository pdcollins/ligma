//! Unified authoritative registry for all supported diffusion, video, audio, and local LLM models.
//!
//! Centralizes repo-ID classification, Diffusers/Transformers pipeline-class mapping, spatial and
//! temporal grid rules, and user-facing model tooltips so `project.rs`, `hf/cache.rs`, `hf/hub.rs`,
//! `hardware.rs`, `prompt_expand/`, and UI dropdowns never drift out of sync.

use crate::hf::cache::{self, ModelCategory};
use crate::project::{ModelAdapter, WorkItemKind};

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
        WorkItemKind::ImageGenerate => {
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
            let clamped = frames.clamp(22, 362);
            let n = ((clamped.saturating_sub(5)) as f32 / 17.0).round() as u32;
            (n.max(1) * 17 + 5).clamp(22, 362)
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
    } else {
        format!(
            "Model `{repo_id}`{size}. ligma automatically selects the matching Python diffusion pipeline."
        )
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
    fn snaps_spatial_and_temporal_grids() {
        assert_eq!(snap_dimension_to_grid(ModelAdapter::Ideogram46, 1000), 992);
        assert_eq!(snap_dimension_to_grid(ModelAdapter::Ideogram46, 1008), 1024);
        assert_eq!(snap_dimension_to_grid(ModelAdapter::Sdxl, 1000), 1008);
        assert_eq!(snap_video_frames(ModelAdapter::MiniMaxH3, 121), 124);
        assert_eq!(snap_video_frames(ModelAdapter::LtxVideo, 120), 121);
        assert_eq!(snap_video_frames(ModelAdapter::Wan22, 80), 81);
    }
}
