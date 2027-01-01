//! Local LLM prompt expansion & Vision I2T (`llama-server`) subsystem.
//! Always run `expand_batch_prompts` and `describe_*` off the Rune UI thread.

pub mod guides;
pub mod ideogram_json;
pub(crate) mod server;
pub mod story;
pub mod vision;

pub use server::{
    TailoredShotPatch, expand_batch_prompts, expand_single_audio_prompt,
    expand_single_work_item_prompt, tailor_character_shots_with_llm,
};
#[cfg(test)]
pub use server::{build_tailor_character_shots_messages, parse_tailored_shots_json};
pub use story::synthesize_character_from_story;
pub use vision::{
    CharacterHeroAnalysis, analyze_character_hero_image, describe_batch_references,
    describe_single_lora_training_image, describe_single_reference_image,
    judge_character_consistency_batch,
};
pub(crate) use vision::{decode_base64, encode_base64};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpandedPromptResult {
    pub prompt: String,
    pub negative_prompt: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpansionFailure {
    pub summary: String,
    pub details: String,
    pub exit_code: Option<i32>,
}

/// Callback events produced during the Phase 1 local LLM prompt expansion pass.
pub enum ExpansionEvent {
    Status {
        work_item_id: String,
        message: String,
    },
    /// Signals that an item finished its Phase 1 prompt expansion work and is returning to
    /// `Queued` while waiting for Phase 2 diffusion execution.
    Queued { work_item_id: String },
    Expanded {
        work_item_id: String,
        result: ExpandedPromptResult,
    },
    AudioExpanded {
        work_item_id: String,
        result: ExpandedPromptResult,
    },
    Failed {
        work_item_id: String,
        failure: ExpansionFailure,
    },
}

#[derive(Clone, Debug)]
pub enum VisionDescribeEvent {
    Status {
        work_item_id: String,
        message: String,
    },
    /// Signals that an item finished its Phase 0 Vision I2T pass and is returning to
    /// `Queued` while waiting for Phase 1 / Phase 2 execution.
    Queued { work_item_id: String },
    Described {
        work_item_id: String,
        input_idx: usize,
        description: String,
        source_hash: String,
    },
    Failed {
        work_item_id: String,
        failure: ExpansionFailure,
    },
}

#[cfg(test)]
mod tests {
    use super::guides::{
        GUIDE_GENERAL, GUIDE_IDEOGRAM_JSON, GUIDE_MINIMAX_H3, GUIDE_WAN22,
        build_audio_expansion_messages, build_expansion_messages, clean_llm_output,
        effective_supports_negative, expansion_response_format, parse_chat_completion_body,
        parse_expansion_response, reference_tag_for_input,
    };
    use super::vision::{build_vision_describe_messages, encode_base64};
    use crate::project::{InputRole, ModelAdapter, PromptFormat, WorkInput, WorkItem};

    #[test]
    fn embeds_prompt_guides_and_builds_model_specific_messages() {
        assert!(!GUIDE_GENERAL.is_empty());
        assert!(!GUIDE_IDEOGRAM_JSON.is_empty());
        assert!(!GUIDE_WAN22.is_empty());
        assert!(GUIDE_MINIMAX_H3.contains("integrated_multimodal_description"));
        assert!(GUIDE_MINIMAX_H3.contains("retention_analysis"));

        let flux = WorkItem::new_image("wi-flux", "Flux");
        let (sys, user) = build_expansion_messages(&flux);
        assert!(sys.contains("FLUX.2-klein"));
        assert!(user.contains(&flux.prompt));

        let mut ideo = WorkItem::new_image("wi-ideo", "Ideo");
        ideo.adapter = ModelAdapter::Ideogram46;
        ideo.prompt_format = PromptFormat::IdeogramJson;
        let (sys_ideo, _) = build_expansion_messages(&ideo);
        assert!(sys_ideo.contains("Ideogram 4.6"));
        assert!(sys_ideo.contains("bbox"));

        // With reference inputs attached, Ideogram JSON switches to `instruction_caption` (no bbox).
        ideo.inputs.push(WorkInput::AssetFile {
            path: "assets/p1.png".to_owned(),
            role: InputRole::Reference,
        });
        let (sys_ideo_edit, _) = build_expansion_messages(&ideo);
        assert!(sys_ideo_edit.contains("instruction_caption"));
        assert!(sys_ideo_edit.contains("NEVER include `bbox`"));

        let wan = WorkItem::new_video("wi-wan", "Wan");
        let (sys_wan, _) = build_expansion_messages(&wan);
        assert!(sys_wan.contains("Wan 2.2"));
    }

    #[test]
    fn model_identity_is_decoupled_from_expand_negative_prompt() {
        let mut z_base = WorkItem::new_image("wi-z", "Z Base");
        z_base.adapter = ModelAdapter::ZImage;
        z_base.model_id = "Tongyi-MAI/Z-Image".to_owned();
        z_base.expand_negative_prompt = false;
        let (sys_z, _) = build_expansion_messages(&z_base);
        assert!(sys_z.contains("Z-Image Base"));
        assert!(!sys_z.contains("Z-Image-Turbo"));

        let mut sd35 = WorkItem::new_image("wi-sd35", "SD 3.5");
        sd35.adapter = ModelAdapter::Sd35;
        sd35.model_id = "stabilityai/stable-diffusion-3.5-large".to_owned();
        sd35.expand_negative_prompt = false;
        let (sys_sd35, _) = build_expansion_messages(&sd35);
        assert!(!sys_sd35.contains("Large-Turbo"));

        let mut ltx2b = WorkItem::new_video("wi-ltx2b", "LTX 2B");
        ltx2b.adapter = ModelAdapter::LtxVideo;
        ltx2b.model_id = "Lightricks/LTX-Video".to_owned();
        ltx2b.expand_negative_prompt = false;
        let (sys_ltx2b, _) = build_expansion_messages(&ltx2b);
        assert!(sys_ltx2b.contains("LTX-Video 2B"));
        assert!(sys_ltx2b.contains("ZERO audio"));
    }

    #[test]
    fn cleans_think_tags_unclosed_think_orphaned_close_and_fences() {
        let raw = "<think>let me reason about lighting...</think>\n```json\n{\"prompt\": \"rainy alley\", \"negative_prompt\": \"blurry\"}\n```";
        assert_eq!(
            clean_llm_output(raw),
            "{\"prompt\": \"rainy alley\", \"negative_prompt\": \"blurry\"}"
        );

        // Unclosed `<think>` at index 0 MUST return empty string (never leak CoT as prompt!).
        assert_eq!(
            clean_llm_output("<think>Still reasoning about lighting and camera..."),
            ""
        );
        // Orphaned closing `</think>` strips leading prefilled reasoning.
        assert_eq!(
            clean_llm_output("Internal reasoning here\n</think>\nA crisp autumn portrait."),
            "A crisp autumn portrait."
        );
        // Preserves quoted signage literals while stripping outer wrapper quotes on plain prose.
        assert_eq!(
            clean_llm_output("\"OPEN 24H\" neon sign glowing in rain"),
            "\"OPEN 24H\" neon sign glowing in rain"
        );
        assert_eq!(
            clean_llm_output("Expanded Prompt: \"A misty alpine lake at dawn.\""),
            "A misty alpine lake at dawn."
        );

        let wan = WorkItem::new_video("wi-wan", "Wan");
        let parsed = parse_expansion_response(&wan, raw).unwrap();
        assert_eq!(parsed.prompt, "rainy alley");
        assert_eq!(parsed.negative_prompt.as_deref(), Some("blurry"));
    }

    #[test]
    fn validates_and_preserves_canonical_key_order_for_ideogram_json() {
        let mut ideo = WorkItem::new_image("wi-ideo", "Ideo");
        ideo.adapter = ModelAdapter::Ideogram46;
        ideo.prompt_format = PromptFormat::IdeogramJson;

        // Invalid or incomplete JSON is rejected.
        assert!(parse_expansion_response(&ideo, "not valid json").is_err());
        assert!(parse_expansion_response(&ideo, r#"{"scene": "neon diner"}"#).is_err());

        // Scrambled input keys must be re-serialized in canonical Ideogram T2I order!
        let scrambled = r##"{
            "compositional_deconstruction": {
                "elements": [{"desc": "Neon sign", "text": "OPEN", "bbox": [40, 60, 160, 940], "type": "text"}],
                "background": "Rainy night diner exterior."
            },
            "style_description": {
                "color_palette": ["#0e1116", "#ff3366"],
                "medium": "photograph",
                "photo": "50mm f/1.8",
                "lighting": "neon reflections",
                "aesthetics": "moody nocturnal"
            },
            "high_level_description": "A moody rainy diner at night with an OPEN neon sign."
        }"##;
        let ok = parse_expansion_response(&ideo, scrambled).unwrap();
        let hi_pos = ok.prompt.find("\"high_level_description\"").unwrap();
        let style_pos = ok.prompt.find("\"style_description\"").unwrap();
        let comp_pos = ok.prompt.find("\"compositional_deconstruction\"").unwrap();
        assert!(hi_pos < style_pos && style_pos < comp_pos);
        // Photo style order: aesthetics -> lighting -> photo -> medium -> color_palette
        let aes_pos = ok.prompt.find("\"aesthetics\"").unwrap();
        let light_pos = ok.prompt.find("\"lighting\"").unwrap();
        let photo_pos = ok.prompt.find("\"photo\"").unwrap();
        let med_pos = ok.prompt.find("\"medium\"").unwrap();
        let pal_pos = ok.prompt.find("\"color_palette\"").unwrap();
        assert!(
            aes_pos < light_pos
                && light_pos < photo_pos
                && photo_pos < med_pos
                && med_pos < pal_pos
        );

        // Both photo and art_style is rejected.
        let bad_style = r#"{
            "high_level_description": "x",
            "style_description": {"photo": "50mm", "art_style": "oil"},
            "compositional_deconstruction": {"background": "sky", "elements": []}
        }"#;
        assert!(parse_expansion_response(&ideo, bad_style).is_err());

        // Edit mode rejects `bbox` and preserves 5-key canonical order.
        ideo.inputs.push(WorkInput::AssetFile {
            path: "assets/p1.png".to_owned(),
            role: InputRole::Reference,
        });
        let edit_with_bbox = r#"{
            "high_level_instruction": "Change coat to navy in image 1.",
            "content_change_instructions": [{"type": "object_modify", "desc": "Navy coat", "bbox": [0, 0, 100, 100]}],
            "content_that_stay_the_same": [],
            "style_change_instructions": [],
            "style_that_stay_the_same": []
        }"#;
        assert!(parse_expansion_response(&ideo, edit_with_bbox).is_err());

        let valid_edit = r#"{
            "style_that_stay_the_same": [{"type": "style_reference", "desc": "Lighting from image 1"}],
            "high_level_instruction": "Change coat to navy in image 1.",
            "content_change_instructions": [{"type": "object_modify", "desc": "Navy wool coat"}],
            "content_that_stay_the_same": [{"type": "object_reference:object_same", "desc": "Face and background from image 1"}],
            "style_change_instructions": []
        }"#;
        let ok_edit = parse_expansion_response(&ideo, valid_edit).unwrap();
        let hli = ok_edit.prompt.find("\"high_level_instruction\"").unwrap();
        let cci = ok_edit
            .prompt
            .find("\"content_change_instructions\"")
            .unwrap();
        assert!(hli < cci);
    }

    #[test]
    fn extracts_wan22_json_from_prose_and_reasoning_content() {
        let wan = WorkItem::new_video("wi-wan", "Wan");
        let body = r#"{
            "choices": [{
                "finish_reason": "stop",
                "message": {
                    "content": "Sure! Here is your Wan 2.2 prompt:\n{\"prompt\": \"Gentle breeze moves hair, locked-off tripod.\", \"negative_prompt\": \"pan, zoom, jitter\"}\n"
                }
            }]
        }"#;
        let parsed = parse_chat_completion_body(&wan, body).unwrap();
        assert_eq!(
            parsed.prompt,
            "Gentle breeze moves hair, locked-off tripod."
        );
        assert_eq!(parsed.negative_prompt.as_deref(), Some("pan, zoom, jitter"));

        let truncated_body = r#"{
            "choices": [{
                "finish_reason": "length",
                "message": {
                    "content": "<think>Still thinking about camera movement...",
                    "reasoning_content": ""
                }
            }]
        }"#;
        let err = parse_chat_completion_body(&wan, truncated_body).unwrap_err();
        assert!(err.contains("max_tokens"));
    }

    #[test]
    fn recovers_malformed_llm_prompt_and_negative_json_glitches() {
        use crate::prompt_expand::guides::parse_audio_expansion_response;

        let mut vid = WorkItem::new_video("vid-foley", "Foley");
        vid.audio.enabled = true;
        vid.audio
            .select_model("tencent/HunyuanVideo-Foley".to_owned());

        // 1. Raw unescaped newline + trailing comma inside JSON.
        let with_nl_and_comma = "{\n\"prompt\": \"Crisp footsteps on gravel.\nGentle wind through pine trees.\",\n\"negative_prompt\": \"music, speech, distortion\",\n}";
        let r1 = parse_audio_expansion_response(&vid, with_nl_and_comma).unwrap();
        assert!(r1.prompt.contains("Crisp footsteps on gravel."));
        assert!(r1.prompt.contains("Gentle wind through pine trees."));
        assert_eq!(
            r1.negative_prompt.as_deref(),
            Some("music, speech, distortion")
        );

        // 2. `negative_prompt` emitted as a JSON array of strings.
        let array_neg =
            r#"{"prompt": "Soft crackling hearth fire", "negative_prompt": ["music", "applause"]}"#;
        let r2 = parse_audio_expansion_response(&vid, array_neg).unwrap();
        assert_eq!(r2.prompt, "Soft crackling hearth fire");
        assert_eq!(r2.negative_prompt.as_deref(), Some("music, applause"));

        // 3. Unescaped inner double quotes inside prompt string.
        let inner_quotes = r#"{"prompt": "Sharp "click" of a wooden latch followed by soft rain", "negative_prompt": "music, hiss"}"#;
        let r3 = parse_audio_expansion_response(&vid, inner_quotes).unwrap();
        assert_eq!(
            r3.prompt,
            r#"Sharp "click" of a wooden latch followed by soft rain"#
        );
        assert_eq!(r3.negative_prompt.as_deref(), Some("music, hiss"));

        // 4. Truncated closing brace/quote.
        let truncated = r#"{"prompt": "Footsteps echoing in stone hall", "negative_prompt": "music, distortion"#;
        let r4 = parse_audio_expansion_response(&vid, truncated).unwrap();
        assert_eq!(r4.prompt, "Footsteps echoing in stone hall");
        assert_eq!(r4.negative_prompt.as_deref(), Some("music, distortion"));

        // 5. Empty prompt field returns a clean single-line diagnostic (no trailing colon/newline).
        let empty_prompt = r#"{"prompt": "", "negative_prompt": "music"}"#;
        let err = parse_audio_expansion_response(&vid, empty_prompt).unwrap_err();
        assert!(!err.contains('\n'));
        assert!(err.contains("empty or missing `prompt`"));
    }

    #[test]
    fn reference_tags_audio_fallbacks_and_bark_duration_work() {
        let mut qwen_edit = WorkItem::new_image("wi-qe", "Edit");
        qwen_edit.adapter = ModelAdapter::QwenImageEdit;
        qwen_edit.inputs.push(WorkInput::AssetFile {
            path: "assets/a.png".to_owned(),
            role: InputRole::Reference,
        });
        assert_eq!(
            reference_tag_for_input(qwen_edit.adapter, &qwen_edit.model_id, &qwen_edit.inputs, 0),
            "Picture 1"
        );

        let mut qwen21 = WorkItem::new_image("wi-q21", "Q21");
        qwen21.adapter = ModelAdapter::QwenImage;
        qwen21.model_id = "Qwen/Qwen-Image-2.1".to_owned();
        qwen21.inputs.push(WorkInput::AssetFile {
            path: "assets/a.png".to_owned(),
            role: InputRole::Reference,
        });
        assert_eq!(
            reference_tag_for_input(qwen21.adapter, &qwen21.model_id, &qwen21.inputs, 0),
            "<image1>"
        );

        // Blank audio prompt on MusicGen asks for instrumental score (never ambient/Foley!).
        let mut vid = WorkItem::new_video("vid-music", "Sunset Drive");
        vid.prompt = "Sports car cruising along coastal highway at golden hour.".to_owned();
        vid.audio.enabled = true;
        vid.audio
            .select_model("facebook/musicgen-stereo-medium".to_owned());
        vid.audio.prompt.clear();
        let (_, usr_mg) = build_audio_expansion_messages(&vid);
        assert!(usr_mg.contains("instrumental musical score"));
        assert!(!usr_mg.contains("ambient/Foley"));

        // Blank audio prompt on Bark includes duration-fitted spoken word budget & tag allowlist.
        vid.audio.select_model("suno/bark-small".to_owned());
        let (sys_bark, usr_bark) = build_audio_expansion_messages(&vid);
        assert!(sys_bark.contains("spoken words total"));
        assert!(sys_bark.contains("[laughs]"));
        assert!(usr_bark.contains("spoken narration or dialogue"));
    }

    #[test]
    fn vision_describe_messages_base64_and_unchanged_expansion_skip_work() {
        assert_eq!(encode_base64(b"hello"), "aGVsbG8=");
        assert_eq!(encode_base64(b"hi"), "aGk=");
        let (sys_f3, usr_f3) = build_vision_describe_messages(
            ModelAdapter::Flux3Klein,
            "black-forest-labs/flux-3-image-klein",
            0,
            "Reference",
        );
        assert!(sys_f3.contains("FLUX.3 Image Klein"));
        assert!(sys_f3.contains("image 1:"));
        assert!(usr_f3.contains("Reference #1"));
        let mut wi_f3 = WorkItem::new_image("wi-f3", "Flux3 Test");
        wi_f3.select_model("black-forest-labs/flux-3-image-klein".to_owned(), None);
        assert_eq!(wi_f3.adapter, ModelAdapter::Flux3Klein);
        assert_eq!(wi_f3.tuning.steps, 16);
        let (sys_f3_exp, _) = build_expansion_messages(&wi_f3);
        assert!(sys_f3_exp.contains("FLUX.3 Image Klein"));
        assert!(sys_f3_exp.contains("16 steps"));

        // MiniMax-H3 structured prompting contracts across T2VA, I2VA, FL2VA, L2VA, Ref2VA, and Ref2VA audio.
        let mut h3 = WorkItem::new_video("wi-h3", "H3 Modes");
        h3.select_model("MiniMaxAI/MiniMax-H3".to_owned(), None);
        h3.tuning.num_frames = Some(192); // 8.00s @ 24 fps
        // 1) T2VA
        let (sys_t2va, _) = build_expansion_messages(&h3);
        assert!(sys_t2va.contains("T2VA"));
        assert!(sys_t2va.contains("integrated_multimodal_description:"));
        assert!(sys_t2va.contains("overall_soundscape:"));
        assert!(sys_t2va.contains("non_diegetic_music:"));
        assert!(sys_t2va.contains("<d>[English]"));
        // 2) I2VA (First Frame only)
        h3.inputs.push(WorkInput::AssetFile {
            path: "assets/start.png".to_owned(),
            role: InputRole::FirstFrame,
        });
        let (sys_i2va, _) = build_expansion_messages(&h3);
        assert!(sys_i2va.contains("I2VA"));
        assert!(sys_i2va.contains("<Picture 1> (from [Shot 1]) is fully referenced."));
        // 3) FL2VA (First + Last Frame)
        h3.inputs.push(WorkInput::AssetFile {
            path: "assets/end.png".to_owned(),
            role: InputRole::LastFrame,
        });
        let (sys_fl2va, _) = build_expansion_messages(&h3);
        assert!(sys_fl2va.contains("FL2VA"));
        assert!(sys_fl2va.contains("8.00-second mark of the target video."));
        // 4) L2VA (Last Frame only)
        h3.inputs.remove(0);
        let (sys_l2va, _) = build_expansion_messages(&h3);
        assert!(sys_l2va.contains("L2VA"));
        assert!(sys_l2va.contains("<Picture 1> (from [Shot N]) aligns with the 8.00-second mark"));
        // 5) Ref2VA (Reference + Audio Reference + LoRA excluded from <Picture N> numbering)
        h3.inputs.clear();
        h3.inputs.push(WorkInput::AssetFile {
            path: "assets/style.safetensors".to_owned(),
            role: InputRole::Lora,
        });
        h3.inputs.push(WorkInput::AssetFile {
            path: "assets/hero.png".to_owned(),
            role: InputRole::Reference,
        });
        h3.inputs.push(WorkInput::AssetFile {
            path: "assets/voice.wav".to_owned(),
            role: InputRole::AudioReference,
        });
        let (sys_ref2va, usr_ref2va) = build_expansion_messages(&h3);
        assert!(sys_ref2va.contains("Ref2VA"));
        assert!(sys_ref2va.contains("subject_definitions:"));
        assert!(sys_ref2va.contains("retention_analysis:"));
        assert!(sys_ref2va.contains("fully_preserved"));
        assert!(sys_ref2va.contains("fully_copy"));
        assert!(usr_ref2va.contains("<Picture 1> [asset `assets/hero.png`"));
        assert!(usr_ref2va.contains("<Audio 1> [asset `assets/voice.wav`"));
        // 6) Post-video MiniMax-H3 audio extraction uses 6-section Ref2VA format
        let mut vid_h3_aud = WorkItem::new_video("wi-wan-h3aud", "Wan + H3 Audio");
        vid_h3_aud.audio.enabled = true;
        vid_h3_aud
            .audio
            .select_model("MiniMaxAI/MiniMax-H3".to_owned());
        let (sys_h3_aud, _) = build_audio_expansion_messages(&vid_h3_aud);
        assert!(sys_h3_aud.contains("subject_definitions:"));
        assert!(sys_h3_aud.contains("overall_soundscape:"));
        assert!(sys_h3_aud.contains("non_diegetic_music:"));
        assert!(sys_h3_aud.contains("The target video is an edited version of <Video 1>."));
        // 7) clean_llm_output preserves MiniMax-H3 structured headers untouched
        let structured = "integrated_multimodal_description: [Shot 1] Live-action, cinematic, a baker opens shutters.\n\noverall_soundscape: Quiet street.\n\nnon_diegetic_music: N/A";
        assert_eq!(clean_llm_output(structured), structured);

        let (sys_flux, usr_flux) = build_vision_describe_messages(
            ModelAdapter::Flux2KleinKv,
            "black-forest-labs/FLUX.2-klein-9b-kv",
            0,
            "Reference",
        );
        assert!(sys_flux.contains("FLUX.2-klein"));
        assert!(usr_flux.contains("Reference #1"));
        let (sys_f2dev, _) = build_vision_describe_messages(
            ModelAdapter::Flux2Dev,
            "black-forest-labs/FLUX.2-dev",
            0,
            "Reference",
        );
        assert!(sys_f2dev.contains("FLUX.2-dev"));
        assert!(sys_f2dev.contains("Mistral 3"));
        let (sys_q21, _) = build_vision_describe_messages(
            ModelAdapter::QwenImage,
            "Qwen/Qwen-Image-2.1",
            0,
            "Reference",
        );
        assert!(sys_q21.contains("<image1>:"));
        let (sys_wan, _) = build_vision_describe_messages(
            ModelAdapter::Wan22,
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
            1,
            "First Frame",
        );
        assert!(sys_wan.contains("Wan 2.2"));
        assert!(sys_wan.contains("A14B"));
        assert!(sys_wan.contains("First Frame:"));
        let (sys_mlx_mus, _) = build_vision_describe_messages(
            ModelAdapter::MlxAudio,
            "mlx-community/MiniMax-Music-1.5",
            0,
            "Reference",
        );
        assert!(sys_mlx_mus.contains("MLX Audio"));
        assert!(sys_mlx_mus.contains("music"));
        assert!(!sys_mlx_mus.contains("Suno Bark"));

        let mut wi = WorkItem::new_image("wi-skip", "Skip Test");
        wi.expand_prompt = true;
        assert!(wi.needs_prompt_expansion("llm-a"));
        wi.expanded_prompt = Some("Expanded text".to_owned());
        wi.expanded_source_hash = Some(wi.expansion_fingerprint("llm-a"));
        assert!(!wi.needs_prompt_expansion("llm-a"));
        // Changing prompt_format invalidates expansion hash.
        wi.prompt_format = PromptFormat::IdeogramJson;
        assert!(wi.needs_prompt_expansion("llm-a"));
    }

    #[test]
    fn prompt_expansion_preserves_unquoted_lora_triggers_and_invalidates_hash() {
        let mut wi = WorkItem::new_image("wi-lora-exp", "Klein LoRA");
        wi.prompt = "a cozy orange cat".to_owned();
        wi.expand_prompt = true;
        let hash_before = wi.expansion_fingerprint("llm-a");

        wi.tuning.loras.push(crate::project::LoraConfig {
            repo_id: "studio/klein-watercolor".to_owned(),
            weight_name: None,
            scale: 0.85,
            target: None,
            trigger_word: Some("wtrclr style".to_owned()),
            auto_apply_trigger: true,
            secondary_triggers: Vec::new(),
            active_secondary_triggers: Vec::new(),
        });
        let hash_after = wi.expansion_fingerprint("llm-a");
        assert_ne!(
            hash_before, hash_after,
            "adding an active LoRA trigger must invalidate cached expansion hash"
        );

        let (sys, user) = build_expansion_messages(&wi);
        assert!(sys.contains("UNQUOTED"));
        assert!(user.contains("wtrclr style"));

        // Even if the local LLM drops the trigger word, parse_expansion_response prepends it unquoted!
        let dropped =
            parse_expansion_response(&wi, "Warm portrait of a tabby cat by the fire.").unwrap();
        assert_eq!(
            dropped.prompt,
            "wtrclr style, Warm portrait of a tabby cat by the fire."
        );
        assert!(!dropped.prompt.contains("\"wtrclr style\""));

        // If the LLM already kept it mid-sentence, do NOT duplicate it!
        let kept = parse_expansion_response(
            &wi,
            "A warm Wtrclr Style portrait of a tabby cat by the fire.",
        )
        .unwrap();
        assert_eq!(
            kept.prompt,
            "A warm Wtrclr Style portrait of a tabby cat by the fire."
        );

        // Ideogram JSON injects cleanly inside `high_level_description` without breaking JSON.
        let mut ideo = WorkItem::new_image("wi-ideo-lora", "Ideo LoRA");
        ideo.adapter = ModelAdapter::Ideogram46;
        ideo.prompt_format = PromptFormat::IdeogramJson;
        ideo.tuning.loras = wi.tuning.loras.clone();
        let raw_ideo = r##"{"high_level_description":"A cozy cafe exterior.","style_description":{"aesthetics":"warm","lighting":"golden hour","art_style":"gouache","medium":"illustration","color_palette":["#ffaa55"]},"compositional_deconstruction":{"background":"Cobblestone street.","elements":[]}}"##;
        let parsed_ideo = parse_expansion_response(&ideo, raw_ideo).unwrap();
        let val: serde_json::Value = serde_json::from_str(&parsed_ideo.prompt).unwrap();
        assert!(
            val["high_level_description"]
                .as_str()
                .unwrap()
                .starts_with("wtrclr style, A cozy cafe exterior.")
        );

        // Malformed overlapping JSON keys must never panic with inverted slice bounds.
        let mut wan = WorkItem::new_video("vid-overlap", "Overlap");
        wan.adapter = ModelAdapter::Wan22;
        wan.expand_negative_prompt = true;
        let _ = parse_expansion_response(&wan, r#"{"negative": "prompt": "cat"}"#);
        let _ = parse_expansion_response(&wan, r#"{"prompt": "negative": "blurry"}"#);
    }

    #[test]
    fn model_tier_prompt_contracts_and_negative_gating_stay_aligned() {
        // 1. FLUX.2-klein-base-9B (undistilled) aligns system prompt with JSON schema + negative prompt,
        //    whereas distilled 9b-kv and 4B stay plain-text CFG-free with distinct budgets.
        let mut base = WorkItem::new_image("wi-f2base", "Klein Base");
        base.select_model("black-forest-labs/FLUX.2-klein-base-9B".to_owned(), None);
        base.expand_prompt = true;
        base.expand_negative_prompt = true;
        assert_eq!(base.tuning.steps, 40);
        assert_eq!(base.tuning.guidance_scale, Some(4.0));
        assert!(effective_supports_negative(&base));
        assert!(expansion_response_format(&base).is_some());
        let (sys_base, usr_base) = build_expansion_messages(&base);
        assert!(sys_base.contains("FLUX.2-klein-base-9B"));
        assert!(sys_base.contains("negative_prompt"));
        assert!(usr_base.contains("Guidance Scale (CFG): 4.0"));

        let mut kv = WorkItem::new_image("wi-f2kv", "Klein KV");
        kv.select_model("black-forest-labs/FLUX.2-klein-9b-kv".to_owned(), None);
        kv.expand_negative_prompt = true;
        assert_eq!(kv.tuning.steps, 4);
        assert!(!effective_supports_negative(&kv));
        assert!(expansion_response_format(&kv).is_none());
        let (sys_kv, _) = build_expansion_messages(&kv);
        assert!(sys_kv.contains("step-distilled"));
        assert!(!sys_kv.contains("negative_prompt"));

        let mut f2dev = WorkItem::new_image("wi-f2dev", "FLUX2 Dev");
        f2dev.select_model("black-forest-labs/FLUX.2-dev".to_owned(), None);
        assert_eq!(f2dev.tuning.steps, 28);
        assert_eq!(f2dev.tuning.guidance_scale, Some(4.0));
        let (sys_dev, _) = build_expansion_messages(&f2dev);
        assert!(sys_dev.contains("Mistral 3"));
        assert!(sys_dev.contains("55–130 words"));

        // 2. Wan 2.2 A14B vs TI2V-5B: both standardize to 704x704 Square; A14B supports dual CFG,
        //    16 fps timing, FLF2V, and Lightning CFG=1.0 without infinite re-expansion.
        let mut a14b = WorkItem::new_video("vid-a14b", "Wan A14B");
        a14b.select_model("Wan-AI/Wan2.2-I2V-A14B-Diffusers".to_owned(), None);
        assert_eq!((a14b.tuning.width, a14b.tuning.height), (704, 704));
        assert_eq!(a14b.tuning.num_frames, Some(81));
        assert_eq!(a14b.tuning.fps, Some(16));
        assert_eq!(a14b.tuning.guidance_scale_2, Some(3.5));
        a14b.expand_prompt = true;
        a14b.expand_negative_prompt = true;
        let (sys_a14b, usr_a14b) = build_expansion_messages(&a14b);
        assert!(sys_a14b.contains("27B MoE"));
        assert!(usr_a14b.contains("Low-Noise Guidance Scale (CFG 2): 3.5"));

        // Asymmetric dual CFG (guidance_scale=1.0, guidance_scale_2=3.5) still supports negative prompt.
        a14b.tuning.guidance_scale = Some(1.0);
        assert!(effective_supports_negative(&a14b));
        // Lightning mode (both CFGs=1.0) disables negative prompt and does NOT cause infinite re-expansion.
        a14b.tuning.guidance_scale_2 = Some(1.0);
        assert!(!effective_supports_negative(&a14b));
        let (sys_lightning, usr_lightning) = build_expansion_messages(&a14b);
        assert!(sys_lightning.contains("Lightning"));
        assert!(usr_lightning.contains("Negative Prompt: inactive"));
        a14b.expanded_prompt = Some("Expanded lightning prompt.".to_owned());
        a14b.expanded_negative_prompt = None;
        a14b.expanded_source_hash = Some(a14b.expansion_fingerprint("llm-a"));
        assert!(!a14b.needs_prompt_expansion("llm-a"));

        let mut ti2v = WorkItem::new_video("vid-5b", "Wan 5B");
        assert_eq!((ti2v.tuning.width, ti2v.tuning.height), (704, 704));
        ti2v.inputs.push(WorkInput::AssetFile {
            path: "assets/a.png".to_owned(),
            role: InputRole::FirstFrame,
        });
        ti2v.inputs.push(WorkInput::AssetFile {
            path: "assets/b.png".to_owned(),
            role: InputRole::LastFrame,
        });
        let (sys_5b, _) = build_expansion_messages(&ti2v);
        assert!(sys_5b.contains("TI2V-5B"));
        assert!(!sys_5b.contains("FLF2V"));

        // 3. HunyuanVideo-1.5 supports negative prompt even if guidance_scale was 1.0.
        let mut hv15 = WorkItem::new_video("vid-hv15", "Hunyuan 1.5");
        hv15.select_model(
            "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v".to_owned(),
            None,
        );
        hv15.tuning.guidance_scale = Some(1.0);
        assert!(effective_supports_negative(&hv15));

        // 4. MlxAudio music repo gets music prompt contract (not TTS speech).
        let mut vid = WorkItem::new_video("vid-mlx-mus", "MLX Music");
        vid.audio.enabled = true;
        vid.audio
            .select_model("mlx-community/MiniMax-Music-1.5".to_owned());
        let (sys_mus, usr_mus) = build_audio_expansion_messages(&vid);
        assert!(sys_mus.contains("MLX Audio Music"));
        assert!(!sys_mus.contains("speakable text"));
        assert!(usr_mus.contains("musical score"));

        // 5. true_cfg_scale and strength changes invalidate expansion_fingerprint.
        let mut qedit = WorkItem::new_image("wi-qedit", "Qwen Edit");
        qedit.select_model("Qwen/Qwen-Image-Edit-2511".to_owned(), None);
        let fp1 = qedit.expansion_fingerprint("llm-a");
        qedit.tuning.true_cfg_scale = Some(1.0);
        let fp2 = qedit.expansion_fingerprint("llm-a");
        assert_ne!(fp1, fp2);
        assert!(!effective_supports_negative(&qedit));

        // 6. Already-expanded Wan 2.2 prompt must NOT re-expand on:
        //    - None vs Some(default) for guidance_scale / guidance_scale_2 / num_frames / fps
        //    - Minor step / CFG tweaks within the same regime (30 -> 25 steps, 3.5 -> 4.0 CFG)
        //    - Same-aspect resolution scaling (704x704 -> 512x512)
        //    - Empty/omitted LLM negative_prompt when expanded_source_hash already matches
        let mut wan_cache = WorkItem::new_video("vid-cache", "Wan Cache");
        wan_cache.select_model("Wan-AI/Wan2.2-I2V-A14B-Diffusers".to_owned(), None);
        wan_cache.expand_prompt = true;
        wan_cache.expand_negative_prompt = true;
        wan_cache.expanded_prompt = Some("Expanded Wan 2.2 motion prompt.".to_owned());
        wan_cache.expanded_negative_prompt = None; // e.g., LLM returned plain-text fallback
        wan_cache.expanded_source_hash = Some(wan_cache.expansion_fingerprint("llm-a"));
        assert!(!wan_cache.needs_prompt_expansion("llm-a"));

        // Clicking Default buttons (Some(default) -> None) keeps the exact same fingerprint.
        wan_cache.tuning.guidance_scale = None;
        wan_cache.tuning.guidance_scale_2 = None;
        wan_cache.tuning.num_frames = None;
        wan_cache.tuning.fps = None;
        assert!(!wan_cache.needs_prompt_expansion("llm-a"));

        // Minor step/CFG tweaks and same-orientation scaling keep the cached expansion.
        wan_cache.tuning.steps = 24;
        wan_cache.tuning.guidance_scale = Some(4.0);
        wan_cache.tuning.width = 512;
        wan_cache.tuning.height = 512;
        assert!(!wan_cache.needs_prompt_expansion("llm-a"));

        // Changing orientation (Square -> 16:9 Landscape) DOES invalidate & re-expand.
        wan_cache.tuning.width = 832;
        wan_cache.tuning.height = 480;
        assert!(wan_cache.needs_prompt_expansion("llm-a"));
        wan_cache.expanded_source_hash = Some(wan_cache.expansion_fingerprint("llm-a"));
        assert!(!wan_cache.needs_prompt_expansion("llm-a"));

        // Crossing into Lightning/distilled regime (steps <= 8 or CFG <= 1.0) DOES invalidate.
        wan_cache.tuning.steps = 4;
        assert!(wan_cache.needs_prompt_expansion("llm-a"));
    }

    #[test]
    fn post_json_cancellable_aborts_immediately_on_cancel() {
        use std::io::Read;
        use std::net::TcpListener;
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::time::{Duration, Instant};

        // Bind a local listener that accepts the request and holds the socket open without
        // replying (simulating a long-running llama-server completion).
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
        listener.set_nonblocking(true).expect("set nonblocking");
        let port = listener.local_addr().unwrap().port();
        let release_server = Arc::new(AtomicBool::new(false));
        let release_clone = Arc::clone(&release_server);
        let server_thread = std::thread::spawn(move || {
            while !release_clone.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let _ = stream.set_read_timeout(Some(Duration::from_millis(200)));
                        let mut buf = [0u8; 512];
                        let _ = stream.read(&mut buf);
                        while !release_clone.load(Ordering::Relaxed) {
                            std::thread::sleep(Duration::from_millis(20));
                        }
                        break;
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(_) => break,
                }
            }
        });

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_trigger = Arc::clone(&cancel);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(80));
            cancel_trigger.store(true, Ordering::Relaxed);
        });

        let start = Instant::now();
        let res = super::server::post_json_cancellable(
            format!("http://127.0.0.1:{port}/v1/chat/completions"),
            "{}".to_owned(),
            30,
            &cancel,
        );
        let elapsed = start.elapsed();

        release_server.store(true, Ordering::Relaxed);
        let _ = server_thread.join();

        assert!(
            matches!(res, Err(super::server::PostError::Cancelled)),
            "expected PostError::Cancelled"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "cancel should abort immediately instead of waiting for 30s timeout (took {elapsed:?})"
        );
    }

    #[test]
    fn story_synthesis_parsing_prompts_and_deterministic_fallbacks() {
        use super::story::{
            build_story_profile_messages, build_story_shots_chunk_messages,
            finalize_profile_with_defaults, merge_story_shots_with_fallbacks,
            parse_story_profile_json, parse_story_shots_json,
        };
        use crate::project::{
            CharacterDomainPreset, CharacterPackSize, CharacterStage, StoryConfig,
            StoryDomainChoice, StoryOutfitPolicy,
        };

        let story = StoryConfig {
            prose: "A tense horror story set in an abandoned lighthouse during a gale. \
                    The keeper faces creeping dread, sudden shock, and angry defiance."
                .to_owned(),
            pack_size: CharacterPackSize::Compact12,
            domain_choice: StoryDomainChoice::Auto,
            outfit_policy: StoryOutfitPolicy::Auto,
            ..StoryConfig::default()
        };

        let (p1_sys, p1_usr) = build_story_profile_messages(&story, "Lighthouse Horror");
        assert!(p1_sys.contains("expression_palette"));
        assert!(p1_sys.contains("NEVER invent physical features"));
        assert!(p1_usr.contains("abandoned lighthouse"));

        // Pass 1 parser strips `<think>` + fences and tolerates sparse partial JSON.
        let raw_p1 = "<think>analyzing horror setting</think>\n```json\n{\
            \"character_name\": \"\",\
            \"trigger_word\": \"\",\
            \"class_token\": \"\",\
            \"inferred_domain\": \"\",\
            \"keep_signature_outfit\": null,\
            \"immutable_traits\": \"\",\
            \"setting_summary\": \"Storm-lashed abandoned lighthouse horror\",\
            \"expression_palette\": [\"wide-eyed shock\", \"tense fear\", \"defensive anger\"],\
            \"environments\": [\"spiral lighthouse stairs\", \"rain-lashed lantern room\"],\
            \"outfits\": [\"wearing a salt-stained yellow oilskin coat\"],\
            \"lighting_moods\": [\"sweeping cold lighthouse beam\"],\
            \"props_and_actions\": [\"gripping brass lantern\"],\
            \"signature_concepts\": [{\"slug\": \"boots\", \"label\": \"Sea Boots\", \"visual_description\": \"heavy black rubber sea boots with worn brass buckles\", \"scope\": \"full_body\"}],\
            \"hero_portrait_prompt\": \"\"\
        }\n```";
        let parsed_p1 = parse_story_profile_json(raw_p1).expect("should parse sparse Story Bible");
        assert_eq!(parsed_p1.signature_concepts.len(), 1);
        assert_eq!(parsed_p1.signature_concepts[0].trigger_token, "ohwx_boots");
        assert_eq!(
            parsed_p1.signature_concepts[0].scope,
            crate::project::ConceptVisibilityScope::FullBody
        );
        let (final_p1, defaulted) =
            finalize_profile_with_defaults(parsed_p1, &story, "Lighthouse Horror");
        assert_eq!(final_p1.character_name, "Lighthouse Horror");
        assert_eq!(final_p1.trigger_word, "lighthou9k");
        assert_eq!(final_p1.class_token, "person");
        assert_eq!(
            final_p1.inferred_domain,
            Some(CharacterDomainPreset::Photorealistic)
        );
        assert!(final_p1.immutable_traits.is_empty());
        assert!(!final_p1.hero_portrait_prompt.is_empty());
        assert!(defaulted.iter().any(|d| d.contains("Character name")));
        assert!(defaulted.iter().any(|d| d.contains("Physical traits")));
        assert!(defaulted.iter().any(|d| d.contains("Hero portrait prompt")));

        // Inverted delimiters never panic.
        assert!(parse_story_profile_json("} {").is_err());
        assert!(parse_story_shots_json("] [").is_err());

        // Pass 2 chunk prompt & fallback merge preserve yaw/framing, repair `{outfit}`/`{trigger}`,
        // and fall back cleanly for omitted slots.
        let blueprints: Vec<_> = crate::project::character_presets::build_default_shots(
            CharacterDomainPreset::Photorealistic,
            CharacterPackSize::Compact12,
            false,
        )
        .into_iter()
        .filter(|s| s.stage == CharacterStage::Stage2Dataset)
        .collect();
        let (p2_sys, p2_usr) = build_story_shots_chunk_messages(
            &story,
            &final_p1,
            CharacterDomainPreset::Photorealistic,
            false,
            &blueprints[..4],
            &[],
            0,
            2,
        );
        assert!(p2_sys.contains("expression_palette"));
        assert!(p2_usr.contains("wide-eyed shock"));

        // Only 2 of 12 shots returned, one missing `{outfit}` and `{trigger}`.
        let raw_p2 = r#"{"shots":[
            {"id":"s2-01","label":"Shocked Lantern Close-Up","prompt_body":"Tight close-up with wide-eyed shock inside the lantern room.","caption_template":"close-up portrait, wide-eyed shock, lantern room","outfit_hint":""},
            {"id":"s2-04","label":"Fearful Stairs Profile","prompt_body":"Right side profile peering down spiral stairs with tense fear, {outfit}.","caption_template":"{trigger}, right side profile, tense fear, {outfit}, spiral lighthouse stairs","outfit_hint":"wearing a heavy wool fisherman sweater"}
        ]}"#;
        let patches = parse_story_shots_json(raw_p2).expect("should parse shot patches");
        assert_eq!(patches.len(), 2);

        let (merged, synth_count, fallback_count) =
            merge_story_shots_with_fallbacks(&blueprints, &patches, &final_p1, false);
        assert_eq!(merged.len(), 12);
        assert_eq!(synth_count, 2);
        assert_eq!(fallback_count, 10);

        // Shot 1 repaired `{outfit}` and `{trigger}` and pulled story outfit fallback.
        assert_eq!(merged[0].label, "Shocked Lantern Close-Up");
        assert!(merged[0].prompt_body.contains("{outfit}"));
        assert!(merged[0].caption_template.starts_with("{trigger}, "));
        assert!(merged[0].caption_template.contains("{outfit}"));
        assert_eq!(
            merged[0].outfit_hint,
            "wearing a salt-stained yellow oilskin coat"
        );
        // Shot 4 kept explicit outfit & preserved `profile_right` expected_yaw.
        assert_eq!(merged[3].id, "s2-04");
        assert_eq!(merged[3].expected_yaw, "profile_right");
        assert_eq!(
            merged[3].outfit_hint,
            "wearing a heavy wool fisherman sweater"
        );
        // Omitted shots fell back to canonical blueprint prompt bodies while preserving geometry.
        assert_eq!(merged[1].id, "s2-02");
        assert_eq!(merged[1].expected_yaw, "three_quarter_right");
        assert_eq!(merged[1].prompt_body, blueprints[1].prompt_body);
    }
}
