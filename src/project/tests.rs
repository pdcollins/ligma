use super::*;

fn unique_temp_dir(label: &str) -> PathBuf {
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "ligma-project-test-{label}-{}-{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn create_scaffolds_layout_and_loads_by_dir_or_manifest() {
    let dir = unique_temp_dir("create");
    let root = dir.join("winter-poster");
    let handle = Project::create(&root, "Winter Poster").unwrap();

    assert!(root.join(PROJECT_FILE).is_file());
    assert!(root.join("assets").is_dir());
    assert!(root.join("prompts").is_dir());
    assert!(root.join("outputs").is_dir());
    assert_eq!(handle.project.name, "Winter Poster");

    let from_dir = Project::load(&root).unwrap();
    assert_eq!(from_dir, handle);

    let from_file = Project::load(&root.join(PROJECT_FILE)).unwrap();
    assert_eq!(from_file, handle);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn save_updates_manifest_with_work_items_and_system_config() {
    let dir = unique_temp_dir("save");
    let mut handle = Project::create(&dir, "Portrait Study").unwrap();
    handle.project.system.offload_mode = OffloadMode::GroupLeaf;
    handle.project.system.max_reference_dim = 1024;

    let mut headshot = WorkItem::new_image("headshot-1", "Headshot 1");
    headshot.inputs.push(WorkInput::AssetFile {
        path: "assets/ref1.png".to_owned(),
        role: InputRole::Reference,
    });
    let mut composite = WorkItem::new_image("composite-1", "Composite 1");
    composite.inputs.push(WorkInput::WorkItemOutput {
        work_item_id: "headshot-1".to_owned(),
        role: InputRole::Reference,
    });
    handle.project.work_items.push(headshot);
    handle.project.work_items.push(composite);

    handle.project.save(&handle.root).unwrap();
    let reloaded = Project::load(&handle.root).unwrap();
    assert_eq!(reloaded.project, handle.project);

    let exported = reloaded.project.to_export_json().unwrap();
    let parsed: Project = serde_json::from_str(&exported).unwrap();
    assert_eq!(parsed, handle.project);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn loads_legacy_v1_project_json_cleanly() {
    let dir = unique_temp_dir("legacy");
    let legacy =
        r#"{"schema_version":1,"name":"Legacy","output_dir":"outputs","assets_dir":"assets"}"#;
    fs::write(dir.join(PROJECT_FILE), legacy).unwrap();
    let loaded = Project::load(&dir).unwrap();
    assert_eq!(loaded.project.name, "Legacy");
    assert_eq!(loaded.project.prompts_dir, "prompts");
    assert_eq!(loaded.project.system, SystemConfig::default());
    assert!(loaded.project.work_items.is_empty());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn validation_rejects_empty_name_duplicate_ids_and_unsafe_paths() {
    let bad_name = Project::new("   ");
    assert!(matches!(
        bad_name.validate(),
        Err(ProjectError::InvalidName)
    ));

    for bad_path in [
        "",
        ".",
        "/etc/passwd",
        "../outside.png",
        "assets/../../secret.png",
        "C:\\Windows\\system32",
        "assets\\ref.png",
    ] {
        let mut p = Project::new("Valid");
        p.reference_images.push(bad_path.to_owned());
        assert!(
            matches!(p.validate(), Err(ProjectError::InvalidPath { .. })),
            "expected invalid path error for {bad_path:?}"
        );
    }

    let mut dup = Project::new("Dup");
    dup.work_items.push(WorkItem::new_image("wi-001", "A"));
    dup.work_items.push(WorkItem::new_image("wi-001", "B"));
    assert!(matches!(
        dup.validate(),
        Err(ProjectError::DuplicateWorkItemId(_))
    ));
}

#[test]
fn save_does_not_overwrite_valid_manifest_on_validation_error() {
    let dir = unique_temp_dir("preserve");
    let mut handle = Project::create(&dir, "Safe").unwrap();
    handle.project.name = String::new();
    assert!(handle.project.save(&dir).is_err());

    let still_valid = Project::load(&dir).unwrap();
    assert_eq!(still_valid.project.name, "Safe");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn retained_output_versioning_asset_import_restore_and_clear_work() {
    let dir = unique_temp_dir("retain-restore");
    let mut handle = Project::create(&dir, "Retain Demo").unwrap();

    // Versioned output path preserves prior files.
    let p1 = allocate_retained_output_path(&dir, "outputs/shot.png");
    assert_eq!(p1, "outputs/shot.png");
    fs::write(dir.join(&p1), vec![1u8; 256]).unwrap();
    let p2 = allocate_retained_output_path(&dir, "outputs/shot.png");
    assert_eq!(p2, "outputs/shot_r2.png");
    fs::write(dir.join(&p2), vec![2u8; 512]).unwrap();

    // Import external asset copies into assets/ cleanly and deduplicates collisions.
    let ext_src = dir.join("external_ref.png");
    fs::write(&ext_src, vec![9u8; 128]).unwrap();
    let rel1 = import_asset_file(&dir, "assets", &ext_src).unwrap();
    assert_eq!(rel1, "assets/external_ref.png");
    assert!(dir.join(&rel1).is_file());
    // Importing the already-imported project asset reuses it without duplicating.
    let rel_same = import_asset_file(&dir, "assets", &dir.join(&rel1)).unwrap();
    assert_eq!(rel_same, "assets/external_ref.png");

    // Record output with an upstream dependency, then restore when original IDs still exist.
    let mut img = WorkItem::new_image("img-001", "Hero");
    img.prompt = "Original hero prompt".to_owned();
    let mut vid = WorkItem::new_video("vid-001", "Clip");
    vid.inputs.push(WorkInput::WorkItemOutput {
        work_item_id: "img-001".to_owned(),
        role: InputRole::FirstFrame,
    });
    handle.project.work_items = vec![img.clone(), vid.clone()];
    let rec = handle.project.record_output(
        "outputs/vid-001.mp4".to_owned(),
        1024,
        vid.clone(),
        vec![img.clone()],
    );

    // Mutate original work item, then restore from OutputRecord -> gets fresh IDs & remapped chain.
    handle.project.work_items[0].prompt = "Modified prompt".to_owned();
    let restored = handle
        .project
        .restore_from_output_record(&rec.id, Some(&dir))
        .unwrap();
    assert_eq!(restored.restored_work_item_ids.len(), 2);
    let restored_img = handle
        .project
        .work_items
        .iter()
        .find(|w| w.id == restored.restored_work_item_ids[0])
        .unwrap();
    let restored_vid = handle
        .project
        .work_items
        .iter()
        .find(|w| w.id == restored.restored_work_item_ids[1])
        .unwrap();
    assert_eq!(restored_img.prompt, "Original hero prompt");
    assert_eq!(
        restored_vid.inputs[0],
        WorkInput::WorkItemOutput {
            work_item_id: restored_img.id.clone(),
            role: InputRole::FirstFrame,
        }
    );

    // Clearing outputs removes files inside outputs/ while keeping assets/ untouched.
    let deleted = clear_outputs_on_disk(&dir, "outputs").unwrap();
    assert_eq!(deleted, 2);
    assert!(dir.join("outputs").is_dir());
    assert!(dir.join("assets/external_ref.png").is_file());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn unique_naming_conflicts_dependents_and_single_restore_work() {
    let dir = unique_temp_dir("unique-naming-restore");
    let mut handle = Project::create(&dir, "Naming Demo").unwrap();

    // Simulate a stale output file on disk even when work_items is empty.
    // Consistent UUID output paths never collide with stale slugged outputs (#13).
    fs::write(dir.join("outputs/image-1.png"), b"old-png").unwrap();
    let (name, path) =
        handle
            .project
            .next_unique_work_item_name_and_path(Some(&dir), "Image", "png");
    assert_eq!(name, "Image 1");
    assert!(path.starts_with("outputs/"));
    assert!(path.ends_with(".png"));
    assert_ne!(path, "outputs/image-1.png");
    assert_eq!(path.len(), "outputs/".len() + 36 + ".png".len());

    // Build a 3-item chain: img -> vid -> cat.
    let mut img = WorkItem::new_image("img-1", "Hero");
    img.output_path = "outputs/hero.png".to_owned();
    let mut vid = WorkItem::new_video("vid-1", "Motion");
    vid.inputs.push(WorkInput::WorkItemOutput {
        work_item_id: "img-1".to_owned(),
        role: InputRole::FirstFrame,
    });
    vid.output_path = "outputs/motion.mp4".to_owned();
    let mut cat = WorkItem::new_concat("cat-1", "Final");
    cat.inputs.push(WorkInput::WorkItemOutput {
        work_item_id: "vid-1".to_owned(),
        role: InputRole::VideoClip,
    });
    cat.output_path = "outputs/final.mp4".to_owned();
    handle.project.work_items = vec![img.clone(), vid.clone(), cat.clone()];

    // Name conflict detection.
    assert!(
        handle
            .project
            .check_work_item_name_conflict("vid-1", "hero")
            .is_some()
    );
    assert!(
        handle
            .project
            .check_work_item_name_conflict("vid-1", "Motion")
            .is_none()
    );

    // Transitive dependent detection.
    assert_eq!(
        handle.project.dependent_work_items("img-1"),
        vec!["vid-1".to_owned(), "cat-1".to_owned()]
    );
    assert_eq!(
        handle.project.dependent_work_items("vid-1"),
        vec!["cat-1".to_owned()]
    );
    assert!(handle.project.dependent_work_items("cat-1").is_empty());

    // Record outputs and test single-item restore (resolves upstream to OutputRef).
    fs::write(dir.join("outputs/hero.png"), b"hero-bytes").unwrap();
    let img_rec =
        handle
            .project
            .record_output("outputs/hero.png".to_owned(), 100, img.clone(), Vec::new());
    let vid_rec = handle.project.record_output(
        "outputs/motion.mp4".to_owned(),
        200,
        vid.clone(),
        vec![img.clone()],
    );
    handle.project.work_items.clear();

    let outcome = handle
        .project
        .restore_single_work_item_from_record(&vid_rec.id, Some(&dir))
        .unwrap();
    assert_eq!(handle.project.work_items.len(), 1);
    let restored = &handle.project.work_items[0];
    assert_eq!(restored.id, outcome.restored_work_item_ids[0]);
    assert_eq!(
        restored.inputs,
        vec![WorkInput::OutputRef {
            output_id: img_rec.id,
            role: InputRole::FirstFrame,
        }]
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn provenance_vault_restores_deleted_assets_replaced_assets_deleted_upstream_outputs_and_prunes() {
    let dir = unique_temp_dir("provenance-vault");
    let mut handle = Project::create(&dir, "Provenance Demo").unwrap();

    fs::write(dir.join("assets/portrait.png"), b"ORIGINAL-PORTRAIT").unwrap();
    fs::write(dir.join("prompts/scene.txt"), b"original prompt file").unwrap();
    fs::write(dir.join("outputs/hero.png"), b"HERO-IMAGE-BYTES").unwrap();
    fs::write(dir.join("outputs/clip.mp4"), b"CLIP-VIDEO-BYTES").unwrap();

    let mut img = WorkItem::new_image("img-1", "Portrait Base");
    img.output_path = "outputs/hero.png".to_owned();
    img.prompt_file = Some("prompts/scene.txt".to_owned());
    img.inputs.push(WorkInput::AssetFile {
        path: "assets/portrait.png".to_owned(),
        role: InputRole::Reference,
    });

    let mut vid = WorkItem::new_video("vid-1", "Portrait Motion");
    vid.output_path = "outputs/clip.mp4".to_owned();
    vid.inputs.push(WorkInput::WorkItemOutput {
        work_item_id: "img-1".to_owned(),
        role: InputRole::FirstFrame,
    });

    let img_blobs = archive_provenance_inputs(
        &dir,
        &[
            ("assets/portrait.png".to_owned(), None),
            ("prompts/scene.txt".to_owned(), None),
        ],
    );
    let vid_blobs = archive_provenance_inputs(
        &dir,
        &[
            ("outputs/hero.png".to_owned(), None),
            ("assets/portrait.png".to_owned(), None),
            ("prompts/scene.txt".to_owned(), None),
        ],
    );
    assert_eq!(img_blobs.len(), 2);
    assert_eq!(vid_blobs.len(), 3);
    // Content-addressed deduplication: identical portrait bytes share the exact same blob path.
    assert_eq!(img_blobs[0].blob_path, vid_blobs[1].blob_path);

    let img_rec = handle.project.record_output_with_provenance(
        "outputs/hero.png".to_owned(),
        16,
        img.clone(),
        Vec::new(),
        img_blobs,
    );
    let vid_rec = handle.project.record_output_with_provenance(
        "outputs/clip.mp4".to_owned(),
        16,
        vid.clone(),
        vec![img.clone()],
        vid_blobs,
    );
    handle
        .project
        .validate()
        .expect("provenance blobs must pass validation");

    // User deletes all work items, deletes the reference asset, deletes the prompt file,
    // and deletes the upstream output + OutputRecord.
    handle.project.work_items.clear();
    fs::remove_file(dir.join("assets/portrait.png")).unwrap();
    fs::remove_file(dir.join("prompts/scene.txt")).unwrap();
    fs::remove_file(dir.join("outputs/hero.png")).unwrap();
    handle.project.output_history.retain(|r| r.id != img_rec.id);

    // 1. Single-item restore of vid_rec recovers deleted upstream output into assets/.
    let single = handle
        .project
        .restore_single_work_item_from_record(&vid_rec.id, Some(&dir))
        .unwrap();
    assert_eq!(single.restored_work_item_ids.len(), 1);
    assert!(single.missing_files.is_empty());
    assert_eq!(single.restored_files, vec!["assets/hero.png".to_owned()]);
    assert_eq!(
        fs::read(dir.join("assets/hero.png")).unwrap(),
        b"HERO-IMAGE-BYTES"
    );
    assert_eq!(
        handle.project.work_items[0].inputs,
        vec![WorkInput::AssetFile {
            path: "assets/hero.png".to_owned(),
            role: InputRole::FirstFrame,
        }]
    );

    // 2. Full-chain restore of vid_rec recovers deleted portrait asset and prompt file.
    let chain = handle
        .project
        .restore_from_output_record(&vid_rec.id, Some(&dir))
        .unwrap();
    assert_eq!(chain.restored_work_item_ids.len(), 2);
    assert!(chain.missing_files.is_empty());
    assert_eq!(
        fs::read(dir.join("assets/portrait.png")).unwrap(),
        b"ORIGINAL-PORTRAIT"
    );
    assert_eq!(
        fs::read(dir.join("prompts/scene.txt")).unwrap(),
        b"original prompt file"
    );

    // 3. Restoring again when identical files already exist reuses them without duplicating.
    let chain_again = handle
        .project
        .restore_from_output_record(&vid_rec.id, Some(&dir))
        .unwrap();
    assert!(chain_again.restored_files.is_empty());

    // 4. If the user replaces assets/portrait.png with different bytes, restore preserves the
    // newer file and recovers the original bytes under a non-colliding `*_restored` filename.
    fs::write(dir.join("assets/portrait.png"), b"DIFFERENT-NEW-PORTRAIT").unwrap();
    let chain_conflict = handle
        .project
        .restore_from_output_record(&vid_rec.id, Some(&dir))
        .unwrap();
    assert_eq!(
        fs::read(dir.join("assets/portrait.png")).unwrap(),
        b"DIFFERENT-NEW-PORTRAIT"
    );
    assert_eq!(
        fs::read(dir.join("assets/portrait_restored.png")).unwrap(),
        b"ORIGINAL-PORTRAIT"
    );
    let restored_img = handle
        .project
        .work_items
        .iter()
        .find(|w| w.id == chain_conflict.restored_work_item_ids[0])
        .unwrap();
    assert_eq!(
        restored_img.inputs,
        vec![WorkInput::AssetFile {
            path: "assets/portrait_restored.png".to_owned(),
            role: InputRole::Reference,
        }]
    );

    // 5. Deleting the final OutputRecord and pruning reclaims all .provenance/ blobs.
    handle.project.output_history.clear();
    let pruned = prune_unreferenced_provenance_blobs(&dir, &handle.project.output_history);
    assert_eq!(pruned, 3);
    assert!(!dir.join(PROVENANCE_DIR).exists());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn composite_prompt_prepends_reference_descriptions_and_clears_expanded() {
    let mut wi = WorkItem::new_image("wi-ref", "Dog Shot");
    wi.prompt = "The dog sits beside the cozy fireplace.".to_owned();
    wi.expanded_prompt = Some("Old expanded".to_owned());
    wi.expanded_negative_prompt = Some("Old neg".to_owned());
    wi.inputs.push(WorkInput::AssetFile {
        path: "assets/dog.png".to_owned(),
        role: InputRole::Reference,
    });
    wi.inputs.push(WorkInput::AssetFile {
        path: "assets/room.png".to_owned(),
        role: InputRole::Reference,
    });
    wi.set_input_description(
        0,
        "Reference 1: golden retriever wearing a red scarf".to_owned(),
    );
    wi.set_input_description(1, "Reference 2: stone cabin living room".to_owned());

    assert_eq!(wi.expanded_prompt, None);
    assert_eq!(wi.expanded_negative_prompt, None);
    assert_eq!(
        wi.composite_prompt(),
        "Reference 1: golden retriever wearing a red scarf\n\nReference 2: stone cabin living room\n\nThe dog sits beside the cozy fireplace."
    );

    wi.remove_input(0);
    assert_eq!(wi.inputs.len(), 1);
    assert_eq!(
        wi.composite_prompt(),
        "Reference 2: stone cabin living room\n\nThe dog sits beside the cozy fireplace."
    );
}

#[test]
fn infer_for_model_routes_all_supported_families_cleanly() {
    let image_cases = [
        (
            "black-forest-labs/flux-3-image-klein",
            ModelAdapter::Flux3Klein,
        ),
        (
            "black-forest-labs/flux-3-image-klein-base",
            ModelAdapter::Flux3Klein,
        ),
        (
            "mflux-community/flux-3-image-klein-mflux-q8",
            ModelAdapter::Flux3Klein,
        ),
        ("unsloth/flux-3-image-klein-GGUF", ModelAdapter::Flux3Klein),
        (
            "black-forest-labs/FLUX.2-klein-9b-kv",
            ModelAdapter::Flux2KleinKv,
        ),
        (
            "black-forest-labs/FLUX.2-klein-4B",
            ModelAdapter::Flux2KleinKv,
        ),
        ("black-forest-labs/FLUX.2-dev", ModelAdapter::Flux2Dev),
        ("diffusers/FLUX.2-dev-bnb-4bit", ModelAdapter::Flux2Dev),
        ("black-forest-labs/FLUX.1-dev", ModelAdapter::Flux1),
        ("black-forest-labs/FLUX.1-schnell", ModelAdapter::Flux1),
        ("black-forest-labs/FLUX.1-Kontext-dev", ModelAdapter::Flux1),
        ("ideogram-ai/Ideogram-4.6-dev", ModelAdapter::Ideogram46),
        ("Qwen/Qwen-Image-Edit-2511", ModelAdapter::QwenImageEdit),
        (
            "unsloth/Qwen-Image-Edit-2511-GGUF",
            ModelAdapter::QwenImageEdit,
        ),
        ("Qwen/Qwen-Image-2.1", ModelAdapter::QwenImage),
        ("Qwen/Qwen-Image-2512", ModelAdapter::QwenImage),
        ("Tongyi-MAI/Z-Image-Turbo", ModelAdapter::ZImage),
        ("Tongyi-MAI/Z-Image", ModelAdapter::ZImage),
        (
            "stabilityai/stable-diffusion-xl-base-1.0",
            ModelAdapter::Sdxl,
        ),
        ("SG161222/RealVisXL_V5.0", ModelAdapter::Sdxl),
        ("stabilityai/stable-diffusion-3.5-large", ModelAdapter::Sd35),
        (
            "stabilityai/stable-diffusion-3.5-medium",
            ModelAdapter::Sd35,
        ),
        (
            "stable-diffusion-v1-5/stable-diffusion-v1-5",
            ModelAdapter::Sd15,
        ),
        ("HiDream-ai/HiDream-I1-Full", ModelAdapter::HiDreamI1),
        ("mock/test", ModelAdapter::Mock),
    ];
    for (repo, expected) in image_cases {
        assert_eq!(
            ModelAdapter::infer_for_model(WorkItemKind::ImageGenerate, repo),
            expected,
            "image routing mismatch for {repo}"
        );
    }

    let video_cases = [
        ("Wan-AI/Wan2.2-TI2V-5B-Diffusers", ModelAdapter::Wan22),
        ("MiniMaxAI/MiniMax-H3", ModelAdapter::MiniMaxH3),
        ("Lightricks/LTX-2.5-Diffusers", ModelAdapter::LtxVideo),
        ("diffusers/LTX-2.3-Diffusers", ModelAdapter::LtxVideo),
        ("Lightricks/LTX-Video", ModelAdapter::LtxVideo),
        (
            "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
            ModelAdapter::HunyuanVideo,
        ),
        ("tencent/HunyuanVideo", ModelAdapter::HunyuanVideo),
        ("zai-org/CogVideoX-5b", ModelAdapter::CogVideoX),
        ("zai-org/CogVideoX1.5-5B-I2V", ModelAdapter::CogVideoX),
        ("mock/video", ModelAdapter::Mock),
    ];
    for (repo, expected) in video_cases {
        assert_eq!(
            ModelAdapter::infer_for_model(WorkItemKind::VideoGenerate, repo),
            expected,
            "video routing mismatch for {repo}"
        );
    }

    // Multi-function models route cleanly in audio mode too.
    assert_eq!(
        ModelAdapter::infer_for_audio_model("MiniMaxAI/MiniMax-H3"),
        ModelAdapter::MiniMaxH3
    );
    assert_eq!(
        ModelAdapter::infer_for_audio_model("Lightricks/LTX-2.5-Diffusers"),
        ModelAdapter::LtxVideo
    );
    assert_eq!(
        ModelAdapter::MiniMaxH3.supported_categories("MiniMaxAI/MiniMax-H3"),
        vec![
            crate::hf::cache::ModelCategory::VideoGeneration,
            crate::hf::cache::ModelCategory::AudioGeneration,
        ]
    );

    // Every single ModelAdapter variant MUST serialize to its exact Python worker `id()`.
    let all_adapters = [
        ModelAdapter::Flux3Klein,
        ModelAdapter::Flux2KleinKv,
        ModelAdapter::Flux2Dev,
        ModelAdapter::Flux1,
        ModelAdapter::Ideogram46,
        ModelAdapter::QwenImageEdit,
        ModelAdapter::QwenImage,
        ModelAdapter::ZImage,
        ModelAdapter::Sdxl,
        ModelAdapter::Sd35,
        ModelAdapter::Sd15,
        ModelAdapter::HiDreamI1,
        ModelAdapter::Wan22,
        ModelAdapter::MiniMaxH3,
        ModelAdapter::LtxVideo,
        ModelAdapter::HunyuanVideo,
        ModelAdapter::CogVideoX,
        ModelAdapter::StableAudio,
        ModelAdapter::AudioLdm2,
        ModelAdapter::MusicGen,
        ModelAdapter::MmAudio,
        ModelAdapter::HunyuanFoley,
        ModelAdapter::TangoFlux,
        ModelAdapter::Bark,
        ModelAdapter::MlxAudio,
        ModelAdapter::VideoConcat,
        ModelAdapter::VideoPostProcess,
        ModelAdapter::LoraTrain,
        ModelAdapter::Mock,
    ];
    for adapter in all_adapters {
        let serialized = serde_json::to_string(&adapter).unwrap();
        assert_eq!(
            serialized,
            format!("\"{}\"", adapter.id()),
            "serde wire ID mismatch for {adapter:?}"
        );
        let roundtrip: ModelAdapter = serde_json::from_str(&serialized).unwrap();
        assert_eq!(roundtrip, adapter);
    }
    // Legacy camel-split aliases remain deserializable for existing saved projects.
    for (legacy, expected) in [
        ("\"mm_audio\"", ModelAdapter::MmAudio),
        ("\"audio_ldm2\"", ModelAdapter::AudioLdm2),
        ("\"music_gen\"", ModelAdapter::MusicGen),
        ("\"tango_flux\"", ModelAdapter::TangoFlux),
        ("\"cog_video_x\"", ModelAdapter::CogVideoX),
        ("\"hi_dream_i1\"", ModelAdapter::HiDreamI1),
        ("\"mini_max_h3\"", ModelAdapter::MiniMaxH3),
    ] {
        let parsed: ModelAdapter = serde_json::from_str(legacy).unwrap();
        assert_eq!(parsed, expected);
    }
}

#[test]
fn variation_output_path_appends_seed_only_for_non_uuid_names() {
    assert!(is_uuid_v4_str("550e8400-e29b-41d4-a716-446655440000"));
    assert!(!is_uuid_v4_str("orange-cat"));
    assert!(!is_uuid_v4_str("550e8400-e29b-41d4-a716-44665544000"));

    assert_eq!(
        variation_output_path("outputs/hero.png", 847291),
        "outputs/hero-847291.png"
    );
    assert_eq!(
        variation_output_path("outputs/shots/cat_shot.mp4", 99),
        "outputs/shots/cat_shot-99.mp4"
    );

    let uuid_base = "outputs/550e8400-e29b-41d4-a716-446655440000.png";
    let uuid_var = variation_output_path(uuid_base, 847291);
    assert_ne!(uuid_var, uuid_base);
    assert!(uuid_var.starts_with("outputs/"));
    assert!(uuid_var.ends_with(".png"));
    let stem = Path::new(&uuid_var).file_stem().unwrap().to_str().unwrap();
    assert!(
        is_uuid_v4_str(stem),
        "UUID base output should produce a fresh UUID stem without appending seed, got {uuid_var}"
    );
}

#[test]
fn queued_work_items_are_immutable_and_support_multiple_snapshots() {
    let mut proj = Project::new("Queue Immutability");
    let mut img = WorkItem::new_image("img-1", "Hero Portrait");
    img.prompt = "red coat in snow".to_owned();
    img.tuning.seed = 101;
    proj.work_items.push(img);

    let q1 = proj.enqueue_work_item("img-1").unwrap();

    // Edit the live work item and queue a second distinct snapshot.
    proj.work_items[0].prompt = "blue jacket on beach".to_owned();
    proj.work_items[0].tuning.seed = 202;
    let q2 = proj.enqueue_work_item("img-1").unwrap();

    // Further edit and then delete the live work item.
    proj.work_items[0].prompt = "deleted prompt".to_owned();
    proj.work_items.clear();

    assert_eq!(proj.queued_items.len(), 2);
    assert_ne!(q1.id, q2.id);
    assert_eq!(proj.queued_items[0].item.prompt, "red coat in snow");
    assert_eq!(proj.queued_items[0].item.tuning.seed, 101);
    assert_eq!(proj.queued_items[1].item.prompt, "blue jacket on beach");
    assert_eq!(proj.queued_items[1].item.tuning.seed, 202);
    assert_eq!(proj.queued_count_for_work_item("img-1"), 2);

    // Removing the first queued entry leaves only the second intact.
    let removed = proj.remove_queued_item(&q1.id).unwrap();
    assert_eq!(removed.id, q1.id);
    assert_eq!(proj.queued_items.len(), 1);
    assert_eq!(proj.queued_items[0].id, q2.id);
}

#[test]
fn legacy_project_json_with_work_item_queued_flag_loads_cleanly() {
    let legacy = r#"{
            "schema_version": 5,
            "name": "Legacy Queue",
            "work_items": [{
                "id": "img-1",
                "name": "Shot 1",
                "queued": true
            }]
        }"#;
    let proj: Project = serde_json::from_str(legacy).unwrap();
    assert_eq!(proj.work_items.len(), 1);
    assert!(proj.queued_items.is_empty());
}

#[test]
fn naming_normalization_prevents_stacked_suffixes_and_uses_consistent_uuid_paths() {
    assert_eq!(strip_auto_name_suffixes("Hero"), "Hero");
    assert_eq!(strip_auto_name_suffixes("Hero (copy)"), "Hero");
    assert_eq!(strip_auto_name_suffixes("Hero (copy 2)"), "Hero");
    assert_eq!(strip_auto_name_suffixes("Hero (restored)"), "Hero");
    assert_eq!(strip_auto_name_suffixes("Hero (restored 3)"), "Hero");
    assert_eq!(strip_auto_name_suffixes("Hero (seed 1234)"), "Hero");
    assert_eq!(
        strip_auto_name_suffixes("Hero (seed 1234) (seed 5678) (copy)"),
        "Hero"
    );
    assert_eq!(strip_auto_name_suffixes("Hero · seed 99123"), "Hero");

    assert_eq!(
        sanitize_export_filename(
            "Sunset Cat (Final)",
            "outputs/550e8400-e29b-41d4-a716-446655440000.png"
        ),
        "Sunset Cat (Final).png"
    );
    assert_eq!(
        sanitize_export_filename("already.png", "outputs/abc.png"),
        "already.png"
    );
    assert_eq!(
        sanitize_export_filename("bad/name:here*", "outputs/abc.mp4"),
        "bad-name-here.mp4"
    );

    let mut proj = Project::new("Naming Consistency");
    proj.work_items.push(WorkItem::new_image("w1", "Hero"));
    assert_eq!(proj.next_unique_copy_name("Hero"), "Hero (copy)");
    proj.work_items
        .push(WorkItem::new_image("w2", "hero (copy)"));
    // Case-insensitive & strips `(copy)` before incrementing -> `Hero (copy 2)`, NOT `Hero (copy) (copy)`.
    assert_eq!(proj.next_unique_copy_name("Hero (copy)"), "Hero (copy 2)");
    assert_eq!(
        proj.next_unique_copy_name("Hero (seed 42)"),
        "Hero (copy 2)"
    );

    assert_eq!(proj.next_unique_restore_name("Hero"), "Hero (restored)");
    proj.work_items
        .push(WorkItem::new_image("w3", "Hero (restored)"));
    // Restoring again -> `Hero (restored 2)`, NOT `Hero (restored) 1`.
    assert_eq!(
        proj.next_unique_restore_name("Hero (seed 99)"),
        "Hero (restored 2)"
    );
    assert_eq!(proj.next_unique_restore_name("Unused"), "Unused");

    // UUID retained allocation produces a fresh UUID instead of `<uuid>_r2.png`.
    let dir = unique_temp_dir("retained-uuid");
    let uuid_path = "outputs/550e8400-e29b-41d4-a716-446655440000.png";
    fs::create_dir_all(dir.join("outputs")).unwrap();
    fs::write(dir.join(uuid_path), b"OLD").unwrap();
    let next = allocate_retained_output_path(&dir, uuid_path);
    assert_ne!(next, uuid_path);
    assert!(!next.contains("_r2"));
    let stem = Path::new(&next).file_stem().unwrap().to_str().unwrap();
    assert!(is_uuid_v4_str(stem));

    // Legacy v5 OutputRecord migration populates clean `display_name`.
    let mut legacy = Project::new("Legacy Display");
    legacy.output_history.push(OutputRecord {
        id: "rec-custom".to_owned(),
        work_item_id: "w1".to_owned(),
        work_item_name: "Hero (seed 42)".to_owned(),
        display_name: String::new(),
        path: "outputs/golden_sunset.png".to_owned(),
        ..OutputRecord::default()
    });
    legacy.output_history.push(OutputRecord {
        id: "rec-uuid".to_owned(),
        work_item_id: "w1".to_owned(),
        work_item_name: "Hero".to_owned(),
        display_name: String::new(),
        path: uuid_path.to_owned(),
        ..OutputRecord::default()
    });
    legacy.migrate_legacy_display_names();
    assert_eq!(legacy.output_history[0].display_name, "golden_sunset");
    assert_eq!(legacy.output_history[1].display_name, "Hero");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn section_tree_recursive_folders_reordering_cycle_guard_and_bundle_roundtrip() {
    let mut tree = SectionTree::default();
    let f_root = tree.create_folder(None, "Characters");
    let f_dup = tree.create_folder(None, "Characters");
    assert_eq!(tree.folder(&f_root).unwrap().name, "Characters");
    assert_eq!(tree.folder(&f_dup).unwrap().name, "Characters 2");

    // Nested recursive subfolder
    let f_sub = tree.create_folder(Some(&f_root), "Hero");
    assert_eq!(
        tree.parent_of_entry(&OrganizedEntry::Folder { id: f_sub.clone() }),
        Some(f_root.clone())
    );

    // Cycle prevention: cannot move a folder into itself or its own child!
    assert!(
        tree.move_entry(
            OrganizedEntry::Folder { id: f_root.clone() },
            Some(&f_sub),
            None,
        )
        .is_err()
    );
    assert!(
        tree.move_entry(
            OrganizedEntry::Folder { id: f_root.clone() },
            Some(&f_root),
            None,
        )
        .is_err()
    );

    // Place items and reorder them
    tree.insert_item_in_folder("a".to_owned(), Some(&f_sub), false);
    tree.insert_item_in_folder("b".to_owned(), Some(&f_sub), false);
    tree.insert_item_in_folder("c".to_owned(), Some(&f_sub), false);
    assert!(tree.reorder_sibling(
        &OrganizedEntry::Item {
            key: "c".to_owned()
        },
        -1
    ));
    assert_eq!(
        tree.children.get(&f_sub).unwrap(),
        &vec![
            OrganizedEntry::Item {
                key: "a".to_owned()
            },
            OrganizedEntry::Item {
                key: "c".to_owned()
            },
            OrganizedEntry::Item {
                key: "b".to_owned()
            },
        ]
    );

    // Move relative (before/after)
    tree.move_entry_relative(
        OrganizedEntry::Item {
            key: "b".to_owned(),
        },
        &OrganizedEntry::Item {
            key: "a".to_owned(),
        },
        false,
    )
    .unwrap();
    assert_eq!(
        tree.children.get(&f_sub).unwrap()[0],
        OrganizedEntry::Item {
            key: "b".to_owned()
        }
    );

    // Delete folder keeping contents lifts children into parent folder
    assert!(tree.delete_folder_keep_contents(&f_sub));
    assert!(tree.folder(&f_sub).is_none());
    assert_eq!(tree.collect_descendant_items(&f_root), vec!["b", "a", "c"]);

    // Bundle round-trip preserves empty folders, nested folders, and display names!
    let src = unique_temp_dir("folders-bundle-src");
    let dst = unique_temp_dir("folders-bundle-dst");
    let mut handle = Project::create(&src.join("proj"), "Folder Bundle").unwrap();
    fs::write(handle.root.join("assets/ref.png"), b"PNG").unwrap();
    let af = handle.project.assets_tree.create_folder(None, "Refs");
    let af_empty = handle
        .project
        .assets_tree
        .create_folder(Some(&af), "Empty Sub");
    handle
        .project
        .assets_tree
        .insert_item_in_folder("assets/ref.png".to_owned(), Some(&af), false);
    handle
        .project
        .rename_asset_display_name("assets/ref.png", "Hero Reference")
        .unwrap();
    handle.project.save(&handle.root).unwrap();

    let bundle_file = src.join("folders.ligma-bundle");
    crate::bundle::pack_project_bundle(&handle.root, &handle.project, &bundle_file, true).unwrap();
    let imported =
        crate::bundle::unpack_project_bundle(&bundle_file, &dst.join("imported")).unwrap();
    assert_eq!(imported.project.assets_tree.folders.len(), 2);
    assert!(imported.project.assets_tree.folder(&af_empty).is_some());
    assert_eq!(
        imported.project.asset_display_name("assets/ref.png"),
        "Hero Reference"
    );

    let _ = fs::remove_dir_all(&src);
    let _ = fs::remove_dir_all(&dst);
}

#[test]
fn duplicate_variation_seeds_on_static_output_path_do_not_loop() {
    let mut p = Project::new("Dup Seeds");
    let mut wi = WorkItem::new_image("wi-1", "Hero");
    wi.output_path = "outputs/hero.png".to_owned();
    p.work_items.push(wi);

    let added = p
        .enqueue_variations_with_active("wi-1", &[42, 42, 42], None, &BTreeMap::new())
        .expect("enqueue variations");
    assert_eq!(added.len(), 3);
    let paths: HashSet<String> = added.iter().map(|q| q.item.output_path.clone()).collect();
    assert_eq!(paths.len(), 3);
}

#[test]
fn section_tree_rejects_missing_anchor_and_disambiguates_moved_folders() {
    let mut tree = SectionTree::default();
    let a = tree.create_folder(None, "Shots");
    let b = tree.create_folder(None, "Archive");
    let sub = tree.create_folder(Some(&b), "Shots");

    // Moving folder into sibling with identical name renames it instead of duplicating.
    tree.move_entry(OrganizedEntry::Folder { id: sub.clone() }, None, None)
        .unwrap();
    let names: HashSet<String> = tree
        .folders
        .iter()
        .filter(|f| f.id == a || f.id == sub)
        .map(|f| f.name.to_ascii_lowercase())
        .collect();
    assert_eq!(names.len(), 2);

    // Relative move against a nonexistent anchor returns an error.
    let res = tree.move_entry_relative(
        OrganizedEntry::Folder { id: a.clone() },
        &OrganizedEntry::Folder {
            id: "missing-anchor".to_owned(),
        },
        true,
    );
    assert!(res.is_err());

    // Relative move against a root-level anchor must succeed (regression for root-key None bug).
    tree.move_entry_relative(
        OrganizedEntry::Folder { id: a.clone() },
        &OrganizedEntry::Folder { id: b.clone() },
        true,
    )
    .unwrap();
    let root_entries = tree.children.get("").unwrap();
    let pos_b = root_entries
        .iter()
        .position(|e| e == &OrganizedEntry::Folder { id: b.clone() })
        .unwrap();
    let pos_a = root_entries
        .iter()
        .position(|e| e == &OrganizedEntry::Folder { id: a.clone() })
        .unwrap();
    assert_eq!(pos_a, pos_b + 1);

    // Validate rejects slashes in folder names.
    tree.folders[0].name = "bad/name".to_owned();
    assert!(tree.validate("assets_tree").is_err());
}

#[test]
fn video_post_process_presets_serde_extension_sync_and_preflight() {
    // 1. Default ModelTuning omits post_process in JSON for backwards compatibility.
    let img = WorkItem::new_image("img-1", "Shot 1");
    let img_json = serde_json::to_string(&img).unwrap();
    assert!(!img_json.contains("\"post_process\""));

    // 2. All 8 presets round-trip and produce non-empty summaries.
    for preset in PostProcessPreset::ALL_RECIPES {
        let cfg = VideoPostProcessConfig::from_preset(preset);
        assert_eq!(cfg.preset, preset);
        assert!(!cfg.compact_summary().is_empty());
        let json = serde_json::to_string(&cfg).unwrap();
        let back: VideoPostProcessConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back, cfg);
    }

    // 3. Extension synchronization tracks codec switches cleanly.
    assert_eq!(
        sync_video_output_extension("outputs/clip.mp4", VideoCodec::ProRes422Hq),
        "outputs/clip.mov"
    );
    assert_eq!(
        sync_video_output_extension("outputs/clip.mov", VideoCodec::Vp9),
        "outputs/clip.webm"
    );
    assert_eq!(
        sync_video_output_extension("outputs/clip.webm", VideoCodec::H265),
        "outputs/clip.mp4"
    );

    // 4. WorkItem in VideoPostProcess mode hides prompts, uses POST badge, and detects changes.
    let mut pp = WorkItem::new_video_post_process("post-1", "Enhance 1");
    assert!(pp.is_video_post_process());
    assert_eq!(pp.badge(), "POST");
    assert!(pp.has_model_selected());
    assert!(!pp.adapter.capabilities(&pp.model_id).uses_prompt);
    assert!(pp.adapter.capabilities(&pp.model_id).uses_post_process);
    assert_eq!(
        crate::workspace::default_chain_role(&pp),
        InputRole::VideoClip
    );

    let mut pp_changed = pp.clone();
    pp_changed.tuning.post_process.interpolation.engine = VfiEngine::Rife425;
    assert!(!pp.matches_prior_run(&pp_changed));

    // 5. Preflight catches missing video input, untiled 4K on 12 GB VRAM, and non-4n+1 VSR chunks;
    //    auto-adjust fixes tiling & 4n+1 alignment cleanly.
    let hw = crate::hardware::HardwareProfile {
        backend: crate::hardware::GpuBackend::Cuda,
        gpu_name: Some("RTX 3080 Ti".to_owned()),
        vram_mb: 12_288,
        system_ram_mb: 32_768,
        compute_cap: Some((8, 6)),
        supports_bf16: true,
        supports_fp8: false,
        unified_memory: false,
        tier: crate::hardware::HardwareTier::MidVram,
    };
    let mut proj = Project::new("PostTest");
    pp.tuning.post_process.upscale.enabled = true;
    pp.tuning.post_process.upscale.engine = UpscaleEngine::UltraSharp4x;
    pp.tuning.post_process.upscale.target_mode = UpscaleTargetMode::TargetResolution;
    pp.tuning.post_process.upscale.target_height = 2160;
    pp.tuning.post_process.upscale.tile_size = TileSizeMode::Off;
    proj.work_items.push(pp.clone());

    let steps =
        crate::queue::plan_execution(&proj.work_items, &["post-1".to_owned()], true).unwrap();
    let warns = crate::hardware::evaluate_queue_compatibility(&hw, &proj.system, &steps);
    assert!(warns.iter().any(|w| w.title.contains("no input video")));
    assert!(warns.iter().any(|w| w.title.contains("Untiled high-res")));

    let fixes =
        crate::hardware::auto_adjust_project_for_preflight(&hw, &mut proj, &["post-1".to_owned()]);
    assert!(fixes.iter().any(|f| f.contains("Tile Size Off -> Auto")));
    assert_eq!(
        proj.work_items[0].tuning.post_process.upscale.tile_size,
        TileSizeMode::Auto
    );
}

#[test]
fn video_post_process_sanitize_extension_edge_cases_and_review_guards() {
    // 1. Extension sync handles empty, dot-in-dir, uppercase, and .m4v cleanly.
    assert_eq!(
        sync_video_output_extension("", VideoCodec::ProRes422Hq),
        "outputs/post-process.mov"
    );
    assert_eq!(
        sync_video_output_extension("v1.2/clip", VideoCodec::Vp9),
        "v1.2/clip.webm"
    );
    assert_eq!(
        sync_video_output_extension("outputs/CLIP.MP4", VideoCodec::ProRes422Hq),
        "outputs/CLIP.mov"
    );
    assert_eq!(
        sync_video_output_extension("outputs/shot.m4v", VideoCodec::Vp9),
        "outputs/shot.webm"
    );

    // 2. Half-up 4n+1 snapping matches Python across edge cases.
    assert_eq!(snap_diffusion_chunk_frames(0), 5);
    assert_eq!(snap_diffusion_chunk_frames(4), 5);
    assert_eq!(snap_diffusion_chunk_frames(7), 9);
    assert_eq!(snap_diffusion_chunk_frames(11), 13);
    assert_eq!(snap_diffusion_chunk_frames(22), 21);
    assert_eq!(snap_diffusion_chunk_frames(999), 65);

    // 3. Partial legacy JSON deserializes cleanly and sanitize() clamps/normalizes fields.
    let mut cfg: VideoPostProcessConfig = serde_json::from_str(
        r#"{
            "upscale": {"enabled": true, "scale_factor": 99.0, "diffusion_chunk_frames": 11, "custom_model_repo": "   "},
            "polish": {"brightness": -9.0, "lut_path": ""},
            "encoding": {"codec": "h264", "quality": "high_quality", "crf": 99, "bit_depth_10bit": true}
        }"#,
    )
    .unwrap();
    cfg.polish.contrast = f32::NAN;
    cfg.sanitize();
    assert_eq!(cfg.upscale.scale_factor, SCALE_FACTOR_RANGE.1);
    assert_eq!(cfg.upscale.diffusion_chunk_frames, 13);
    assert_eq!(cfg.upscale.custom_model_repo, None);
    assert_eq!(cfg.polish.brightness, BRIGHTNESS_RANGE.0);
    assert_eq!(cfg.polish.contrast, 1.0);
    assert_eq!(cfg.polish.lut_path, None);
    assert!(!cfg.encoding.bit_depth_10bit);
    assert_eq!(cfg.encoding.crf, 18);

    // VP9 custom CRF preserves valid values up to 45 and clamps beyond.
    cfg.encoding.codec = VideoCodec::Vp9;
    cfg.encoding.quality = VideoQualityPreset::Custom;
    cfg.encoding.crf = 38;
    cfg.sanitize();
    assert_eq!(cfg.encoding.crf, 38);
    cfg.encoding.crf = 80;
    cfg.sanitize();
    assert_eq!(cfg.encoding.crf, 45);

    // 4. RIFE does not require OpenCV; tiling hint branches on target_mode.
    let mut rife_only = VideoPostProcessConfig::default();
    rife_only.interpolation.engine = VfiEngine::Rife425;
    assert!(!rife_only.needs_opencv());
    assert!(rife_only.needs_rife());

    let mut scale_2x = VideoPostProcessConfig::default();
    scale_2x.upscale.enabled = true;
    scale_2x.upscale.engine = UpscaleEngine::UltraSharp4x;
    scale_2x.upscale.target_mode = UpscaleTargetMode::ScaleFactor;
    scale_2x.upscale.scale_factor = 2.0;
    scale_2x.upscale.target_height = 2160; // inactive field
    scale_2x.upscale.tile_size = TileSizeMode::Off;
    assert!(!scale_2x.needs_tiling_hint(8.0));

    // 5. Leaving POST mode resets .mov -> .mp4 and strips VideoClip inputs.
    let mut wi = WorkItem::new_video_post_process("post-switch", "Clip");
    wi.output_path = "outputs/clip.mov".to_owned();
    wi.inputs.push(WorkInput::AssetFile {
        path: "assets/source.mp4".to_owned(),
        role: InputRole::VideoClip,
    });
    wi.input_descriptions.push("desc".to_owned());
    wi.select_model(
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned(),
        Some(ModelAdapter::Wan22),
    );
    assert_eq!(wi.adapter, ModelAdapter::Wan22);
    assert_eq!(wi.output_path, "outputs/clip.mp4");
    assert!(wi.inputs.is_empty());

    // 6. Preflight rejects non-video input (Critical), warns on >1 inputs, and downgrades
    //    CPU-only to Warning for non-VSR post-processing vs Critical for Diffusion VSR.
    let cpu_hw = crate::hardware::HardwareProfile {
        backend: crate::hardware::GpuBackend::CpuOnly,
        gpu_name: None,
        vram_mb: 0,
        system_ram_mb: 16_384,
        compute_cap: None,
        supports_bf16: false,
        supports_fp8: false,
        unified_memory: false,
        tier: crate::hardware::HardwareTier::Unsupported,
    };
    let mut bad_img_pp = WorkItem::new_video_post_process("post-bad", "BadInput");
    bad_img_pp.inputs.push(WorkInput::AssetFile {
        path: "assets/photo.png".to_owned(),
        role: InputRole::VideoClip,
    });
    bad_img_pp.inputs.push(WorkInput::AssetFile {
        path: "assets/clip2.mp4".to_owned(),
        role: InputRole::VideoClip,
    });
    let proj_bad = Project {
        work_items: vec![bad_img_pp],
        ..Project::new("BadInput")
    };
    let steps_bad =
        crate::queue::plan_execution(&proj_bad.work_items, &["post-bad".to_owned()], true).unwrap();
    let warns_bad =
        crate::hardware::evaluate_queue_compatibility(&cpu_hw, &proj_bad.system, &steps_bad);
    assert!(warns_bad.iter().any(|w| {
        w.severity == crate::hardware::WarningSeverity::Critical
            && w.title.contains("not a video file")
    }));
    assert!(warns_bad.iter().any(|w| {
        w.severity == crate::hardware::WarningSeverity::Warning
            && w.title.contains("will run on CPU")
    }));

    // Multi-clip VideoPostProcess with 2 valid video clips should NOT warn about "only the first clip".
    let mut multi_ok_pp = WorkItem::new_video_post_process("post-multi", "MultiClip");
    multi_ok_pp.inputs.push(WorkInput::AssetFile {
        path: "assets/clip1.mp4".to_owned(),
        role: InputRole::VideoClip,
    });
    multi_ok_pp.inputs.push(WorkInput::AssetFile {
        path: "assets/clip2.mp4".to_owned(),
        role: InputRole::VideoClip,
    });
    let proj_multi = Project {
        work_items: vec![multi_ok_pp],
        ..Project::new("MultiClip")
    };
    let steps_multi =
        crate::queue::plan_execution(&proj_multi.work_items, &["post-multi".to_owned()], true)
            .unwrap();
    let warns_multi =
        crate::hardware::evaluate_queue_compatibility(&cpu_hw, &proj_multi.system, &steps_multi);
    assert!(
        !warns_multi
            .iter()
            .any(|w| w.severity == crate::hardware::WarningSeverity::Critical),
        "2 valid video clips on VideoPostProcess should have zero critical warnings: {warns_multi:?}"
    );

    // Diffusion VSR on CPU stays Critical and emits the Experimental warning.
    let mut vsr_pp = WorkItem::new_video_post_process("post-vsr", "Vsr");
    vsr_pp.inputs.push(WorkInput::AssetFile {
        path: "assets/clip.mp4".to_owned(),
        role: InputRole::VideoClip,
    });
    vsr_pp.tuning.post_process.upscale.enabled = true;
    vsr_pp.tuning.post_process.upscale.engine = UpscaleEngine::SeedVr2;
    let proj_vsr = Project {
        work_items: vec![vsr_pp],
        ..Project::new("Vsr")
    };
    let steps_vsr =
        crate::queue::plan_execution(&proj_vsr.work_items, &["post-vsr".to_owned()], true).unwrap();
    let warns_vsr =
        crate::hardware::evaluate_queue_compatibility(&cpu_hw, &proj_vsr.system, &steps_vsr);
    assert!(warns_vsr.iter().any(|w| {
        w.severity == crate::hardware::WarningSeverity::Critical && w.title.contains("CPU-only")
    }));
    assert!(warns_vsr.iter().any(|w| {
        w.severity == crate::hardware::WarningSeverity::Warning && w.title.contains("experimental")
    }));
}

#[test]
fn video_post_process_enum_serde_matches_canonical_ids_and_legacy_aliases() {
    fn assert_serde_eq<T>(val: T, expected: &str)
    where
        T: serde::Serialize + for<'de> serde::Deserialize<'de> + PartialEq + std::fmt::Debug,
    {
        let serialized = serde_json::to_value(&val).unwrap();
        assert_eq!(serialized.as_str(), Some(expected), "variant {val:?}");
        let back: T = serde_json::from_value(serialized).unwrap();
        assert_eq!(back, val);
    }

    // 1. Every single enum variant must serialize identically to its canonical `.id()`.
    for preset in [
        PostProcessPreset::Custom,
        PostProcessPreset::RealisticCinemaUpscale,
        PostProcessPreset::Realistic4kSmooth60,
        PostProcessPreset::RealisticFacePolish,
        PostProcessPreset::RealisticDiffusionRestore,
        PostProcessPreset::AnimeCrisp1080p,
        PostProcessPreset::AnimeSmooth60,
        PostProcessPreset::SmoothSlowMotion,
        PostProcessPreset::QuickFfmpegPolish,
    ] {
        assert_serde_eq(preset, preset.id());
    }
    for mode in TemporalCleanupMode::ALL {
        assert_serde_eq(mode, mode.id());
    }
    for engine in UpscaleEngine::ALL {
        assert_serde_eq(engine, engine.id());
    }
    for tile in TileSizeMode::ALL {
        assert_serde_eq(tile, tile.id());
    }
    for face in FaceRestoreEngine::ALL {
        assert_serde_eq(face, face.id());
    }
    for vfi in VfiEngine::ALL {
        assert_serde_eq(vfi, vfi.id());
    }
    for deband in DebandMode::ALL {
        assert_serde_eq(deband, deband.id());
    }
    for sharpen in SharpenMode::ALL {
        assert_serde_eq(sharpen, sharpen.id());
    }
    for look in ColorLookPreset::ALL {
        assert_serde_eq(look, look.id());
    }
    for grain in FilmGrainPreset::ALL {
        assert_serde_eq(grain, grain.id());
    }
    for codec in VideoCodec::ALL {
        assert_serde_eq(codec, codec.id());
    }
    for quality in VideoQualityPreset::ALL {
        assert_serde_eq(quality, quality.id());
    }
    for audio in PostProcessAudioMode::ALL {
        assert_serde_eq(audio, audio.id());
    }
    assert_serde_eq(UpscaleTargetMode::ScaleFactor, "scale_factor");
    assert_serde_eq(UpscaleTargetMode::TargetResolution, "target_resolution");
    assert_serde_eq(VfiRateMode::Multiplier, "multiplier");
    assert_serde_eq(VfiRateMode::TargetFps, "target_fps");

    // 2. Legacy serde `snake_case` keys saved in older `project.json` files must still deserialize.
    assert_eq!(
        serde_json::from_str::<PostProcessPreset>("\"realistic4k_smooth60\"").unwrap(),
        PostProcessPreset::Realistic4kSmooth60
    );
    assert_eq!(
        serde_json::from_str::<PostProcessPreset>("\"anime_crisp1080p\"").unwrap(),
        PostProcessPreset::AnimeCrisp1080p
    );
    assert_eq!(
        serde_json::from_str::<PostProcessPreset>("\"anime_smooth60\"").unwrap(),
        PostProcessPreset::AnimeSmooth60
    );
    assert_eq!(
        serde_json::from_str::<TemporalCleanupMode>("\"strong_denoise_nl_means\"").unwrap(),
        TemporalCleanupMode::StrongDenoiseNlMeans
    );
    assert_eq!(
        serde_json::from_str::<UpscaleEngine>("\"real_esrgan_x2_plus\"").unwrap(),
        UpscaleEngine::RealEsrganX2Plus
    );
    assert_eq!(
        serde_json::from_str::<UpscaleEngine>("\"real_esrgan_x4_plus\"").unwrap(),
        UpscaleEngine::RealEsrganX4Plus
    );
    assert_eq!(
        serde_json::from_str::<UpscaleEngine>("\"ultra_sharp4x\"").unwrap(),
        UpscaleEngine::UltraSharp4x
    );
    assert_eq!(
        serde_json::from_str::<UpscaleEngine>("\"nomos8k_sc4x\"").unwrap(),
        UpscaleEngine::Nomos8kSc4x
    );
    assert_eq!(
        serde_json::from_str::<UpscaleEngine>("\"real_esrgan_anime6_b\"").unwrap(),
        UpscaleEngine::RealEsrganAnime6B
    );
    assert_eq!(
        serde_json::from_str::<FaceRestoreEngine>("\"code_former\"").unwrap(),
        FaceRestoreEngine::CodeFormer
    );
    assert_eq!(
        serde_json::from_str::<VfiEngine>("\"rife425\"").unwrap(),
        VfiEngine::Rife425
    );
    assert_eq!(
        serde_json::from_str::<VfiEngine>("\"rife426\"").unwrap(),
        VfiEngine::Rife426
    );
    assert_eq!(
        serde_json::from_str::<VfiEngine>("\"rife422_lite\"").unwrap(),
        VfiEngine::Rife422Lite
    );
    assert_eq!(
        serde_json::from_str::<FilmGrainPreset>("\"fine35mm\"").unwrap(),
        FilmGrainPreset::Fine35mm
    );
    assert_eq!(
        serde_json::from_str::<FilmGrainPreset>("\"heavy16mm\"").unwrap(),
        FilmGrainPreset::Heavy16mm
    );
    assert_eq!(
        serde_json::from_str::<VideoCodec>("\"pro_res422_hq\"").unwrap(),
        VideoCodec::ProRes422Hq
    );
}

#[test]
fn video_post_process_queue_summary_omits_unused_prompt_and_uses_post_badge() {
    let mut wi = WorkItem::new_video("vid-1", "Video 1");
    assert!(!wi.prompt.trim().is_empty());
    wi.select_model(
        VIDEO_POST_PROCESS_MODEL_ID.to_owned(),
        Some(ModelAdapter::VideoPostProcess),
    );
    assert!(wi.is_video_post_process());

    // Even though the underlying Video work item still retains its prior prompt text,
    // queue subtitles and hover tooltips must omit it and show only post-processing metadata.
    let subtitle = wi.queue_summary_subtitle();
    assert!(!subtitle.contains(&wi.prompt));
    assert!(!subtitle.contains('"'));
    assert!(subtitle.contains("SPAN"));

    let queued = QueuedWorkItem {
        id: "q-1".to_owned(),
        source_work_item_id: wi.id.clone(),
        item: wi.clone(),
        ..QueuedWorkItem::default()
    };
    let tip = queued.detail_tooltip();
    assert!(!tip.contains("Prompt:"));
    assert!(!tip.contains(&wi.prompt));
    assert!(tip.contains("[POST]"));

    let step = crate::queue::PlannedStep {
        item: wi.clone(),
        resolved_inputs: Vec::new(),
        audio_resolved_inputs: Vec::new(),
        skip_unchanged_output: None,
        skip_unchanged_backup: None,
        variation_of: None,
        source_work_item_id: None,
        character_shot_id: None,
    };
    let summaries = crate::network::QueuedJobItemSummary::from_planned_steps(&[step]);
    assert_eq!(summaries.len(), 1);
    assert_eq!(summaries[0].kind_badge, "POST");
    assert!(!summaries[0].subtitle.contains(&wi.prompt));
    assert!(!summaries[0].subtitle.contains('"'));
}

#[test]
fn lora_train_config_presets_sanitize_and_preflight_validation() {
    let mut wi = WorkItem::new_lora_train("lora-1", "Character LoRA");
    assert_eq!(wi.kind, WorkItemKind::LoraTrain);
    assert_eq!(wi.adapter, ModelAdapter::LoraTrain);
    assert_eq!(wi.badge(), "LORA");
    assert!(wi.output_path.ends_with(".safetensors"));
    assert_eq!(wi.tuning.lora_train.preset, LoraTrainPreset::Character);
    assert!(wi.tuning.lora_train.face_aware_crop);
    assert_eq!(
        wi.tuning.lora_train.effective_trigger_phrase(),
        "ohwx person"
    );

    // Switching presets updates hyperparams + default class token while keeping trigger_word.
    wi.tuning.lora_train.trigger_word = "mira9k".to_owned();
    wi.tuning.lora_train.apply_preset(LoraTrainPreset::Style);
    assert_eq!(wi.tuning.lora_train.trigger_word, "mira9k");
    assert_eq!(wi.tuning.lora_train.class_token, "style");
    assert_eq!(wi.tuning.lora_train.rank, 32);
    assert!(!wi.tuning.lora_train.face_aware_crop);

    // Sanitize clamps out-of-range values and snaps resolution to 16 px grid.
    wi.tuning.lora_train.resolution = 777;
    wi.tuning.lora_train.rank = 999;
    wi.tuning.lora_train.learning_rate = 5.0;
    wi.tuning.lora_train.sanitize();
    assert_eq!(wi.tuning.lora_train.resolution % 16, 0);
    assert_eq!(wi.tuning.lora_train.rank, 256);
    assert!(wi.tuning.lora_train.learning_rate <= 1e-2);

    // Selecting a FLUX.2-klein base vs distilled checkpoint preserves lora_train config & updates sample_steps.
    wi.select_model(
        "black-forest-labs/FLUX.2-klein-base-9B".to_owned(),
        Some(ModelAdapter::LoraTrain),
    );
    assert_eq!(wi.tuning.lora_train.trigger_word, "mira9k");
    assert_eq!(wi.tuning.lora_train.sample_steps, 20);
    wi.select_model(
        "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
        Some(ModelAdapter::LoraTrain),
    );
    assert_eq!(wi.tuning.lora_train.trigger_word, "mira9k");
    assert_eq!(wi.tuning.lora_train.sample_steps, 4);

    // Preflight warns on distilled checkpoint and blocks missing training images.
    let hw = crate::hardware::HardwareProfile {
        backend: crate::hardware::GpuBackend::Cuda,
        gpu_name: Some("RTX 4090".to_owned()),
        vram_mb: 24_576,
        system_ram_mb: 65_536,
        unified_memory: false,
        supports_bf16: true,
        supports_fp8: true,
        compute_cap: Some((8, 9)),
        tier: crate::hardware::HardwareTier::HighVram,
    };
    let sys = SystemConfig::default();
    let step = crate::queue::PlannedStep {
        item: wi.clone(),
        resolved_inputs: Vec::new(),
        audio_resolved_inputs: Vec::new(),
        skip_unchanged_output: None,
        skip_unchanged_backup: None,
        variation_of: None,
        source_work_item_id: None,
        character_shot_id: None,
    };
    let warns = crate::hardware::evaluate_queue_compatibility(&hw, &sys, &[step]);
    assert!(
        warns
            .iter()
            .any(|w| w.severity == crate::hardware::WarningSeverity::Critical
                && w.title.contains("no training images")),
        "expected critical missing-images warning: {warns:?}"
    );
    assert!(
        warns
            .iter()
            .any(|w| w.severity == crate::hardware::WarningSeverity::Warning
                && w.title.contains("step-distilled")),
        "expected distilled base warning: {warns:?}"
    );
}

#[test]
fn character_dataset_presets_prompts_scoring_and_queue_expansion() {
    let mut wi = WorkItem::new_character_dataset("char-1", "Mira Studio");
    assert_eq!(wi.kind, WorkItemKind::CharacterDataset);
    assert_eq!(wi.badge(), "CHAR");
    assert_eq!(wi.tuning.character_dataset.shots.len(), 28); // 8 Stage 1 + 20 Stage 2

    wi.select_model(
        "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
        Some(ModelAdapter::Flux2KleinKv),
    );
    assert_eq!(wi.tuning.steps, 6);
    assert_eq!(wi.tuning.max_reference_dim, Some(1024));
    assert_eq!(
        crate::models::character_reference_support(wi.adapter, &wi.model_id),
        crate::models::ReferenceSupport::MultiRef
    );

    // Pack switching updates Stage 2 shot counts cleanly while keeping all 8 Stage 1 anchors.
    wi.tuning
        .character_dataset
        .apply_pack_preset(CharacterPackSize::Compact12);
    assert_eq!(wi.tuning.character_dataset.shots.len(), 20); // 8 + 12
    wi.tuning
        .character_dataset
        .apply_pack_preset(CharacterPackSize::Comprehensive32);
    assert_eq!(wi.tuning.character_dataset.shots.len(), 40); // 8 + 32

    // Adapter-aware prompt composition & anti-bleed captions.
    wi.tuning.character_dataset.trigger_word = "mira9k".to_owned();
    wi.tuning.character_dataset.class_token = "woman".to_owned();
    wi.tuning.character_dataset.identity_summary =
        "late 20s, wavy dark auburn hair, green eyes, light freckles".to_owned();
    wi.tuning.character_dataset.removable_traits = "blue studio hoodie, gray backdrop".to_owned();
    let s2 = wi
        .tuning
        .character_dataset
        .shots
        .iter()
        .find(|s| s.id == "s2-01")
        .unwrap()
        .clone();
    let qwen_prompt = wi.tuning.character_dataset.compose_shot_prompt(
        ModelAdapter::QwenImageEdit,
        "Qwen/Qwen-Image-Edit-2511",
        &s2,
        2,
    );
    assert!(qwen_prompt.contains("Picture 1"));
    assert!(qwen_prompt.contains("Picture 2"));
    assert!(qwen_prompt.contains("blue studio hoodie"));
    let flux_prompt = wi.tuning.character_dataset.compose_shot_prompt(
        ModelAdapter::Flux2KleinKv,
        "black-forest-labs/FLUX.2-klein-9b-kv",
        &s2,
        1,
    );
    assert!(flux_prompt.contains("reference image"));
    let caption = wi.tuning.character_dataset.build_anti_bleed_caption(&s2);
    assert!(caption.starts_with("mira9k woman"));
    assert!(!caption.contains("green eyes"));

    // Best-of-K selection with angle-aware thresholding & duplicate filtering.
    wi.tuning.character_dataset.min_identity_score = 0.50;
    wi.tuning.character_dataset.record_candidate(
        "s2-01",
        "out-a".to_owned(),
        "outputs/a.png".to_owned(),
        11,
    );
    wi.tuning.character_dataset.record_candidate(
        "s2-01",
        "out-b".to_owned(),
        "outputs/b.png".to_owned(),
        12,
    );
    wi.tuning.character_dataset.record_candidate(
        "s2-04",
        "out-prof".to_owned(),
        "outputs/p.png".to_owned(),
        13,
    );
    if let Some(cands) = wi.tuning.character_dataset.candidates.get_mut("s2-01") {
        cands[0].identity_score = Some(0.61);
        cands[1].identity_score = Some(0.82);
        cands[1].yaw_bucket = Some("front".to_owned());
    }
    if let Some(cands) = wi.tuning.character_dataset.candidates.get_mut("s2-04") {
        // Profile threshold relaxes by 0.10 -> 0.40, so 0.44 passes!
        cands[0].identity_score = Some(0.44);
        cands[0].yaw_bucket = Some("profile_right".to_owned());
    }
    wi.tuning.character_dataset.apply_best_of_k_selection();
    let cands_01 = &wi.tuning.character_dataset.candidates["s2-01"];
    assert!(!cands_01[0].selected);
    assert!(cands_01[1].selected);
    assert!(wi.tuning.character_dataset.candidates["s2-04"][0].selected);

    // Queue expansion for Stage 1 (4 shots) and Stage 2 (with promoted anchor attached).
    let mut proj = Project::new("Char Project");
    wi.inputs.push(WorkInput::AssetFile {
        path: "assets/hero.png".to_owned(),
        role: InputRole::Reference,
    });
    let anchor_rec = proj.record_output(
        "outputs/s1_front.png".to_owned(),
        1024,
        WorkItem::new_image("s1-img", "Anchor"),
        Vec::new(),
    );
    wi.tuning
        .character_dataset
        .apply_pack_preset(CharacterPackSize::Compact12);
    wi.tuning.character_dataset.record_candidate(
        "s1-front",
        anchor_rec.id.clone(),
        anchor_rec.path.clone(),
        101,
    );
    assert!(
        wi.tuning
            .character_dataset
            .toggle_anchor_promotion("s1-front", &anchor_rec.id)
    );
    proj.work_items.push(wi);

    let s1_entries = proj
        .enqueue_character_shots_with_active(
            "char-1",
            &CharacterRunMode::Stage1Anchors,
            &BTreeMap::new(),
        )
        .expect("stage 1 should enqueue 8 canonical anchors");
    assert_eq!(s1_entries.len(), 8);
    assert_eq!(s1_entries[0].character_shot_id.as_deref(), Some("s1-front"));
    assert!(
        s1_entries
            .iter()
            .any(|e| e.character_shot_id.as_deref() == Some("s1-3q-right"))
    );
    assert!(
        s1_entries
            .iter()
            .any(|e| e.character_shot_id.as_deref() == Some("s1-profile-right"))
    );
    assert!(
        s1_entries
            .iter()
            .any(|e| e.character_shot_id.as_deref() == Some("s1-fullbody-left"))
    );
    assert!(
        s1_entries
            .iter()
            .any(|e| e.character_shot_id.as_deref() == Some("s1-fullbody-right"))
    );
    assert_eq!(s1_entries[0].item.kind, WorkItemKind::ImageGenerate);

    let s2_entries = proj
        .enqueue_character_shots_with_active(
            "char-1",
            &CharacterRunMode::Stage2Dataset,
            &BTreeMap::new(),
        )
        .expect("stage 2 should enqueue 12 shots");
    assert_eq!(s2_entries.len(), 12);
    // Multi-ref FLUX.2-klein receives [Hero, Promoted Anchor] = 2 Reference inputs!
    assert_eq!(s2_entries[0].item.inputs.len(), 2);

    // Stage 1 2x2 turnaround grid mode queues 1 single 1536x1536 grid job tagged `__turnaround_grid__`.
    proj.work_items[0]
        .tuning
        .character_dataset
        .use_turnaround_grid_stage1 = true;
    let grid_entries = proj
        .enqueue_character_shots_with_active(
            "char-1",
            &CharacterRunMode::Stage1Anchors,
            &BTreeMap::new(),
        )
        .expect("2x2 turnaround should enqueue 1 grid shot");
    assert_eq!(grid_entries.len(), 1);
    assert_eq!(
        grid_entries[0].character_shot_id.as_deref(),
        Some("__turnaround_grid__")
    );
    assert_eq!(grid_entries[0].item.tuning.width, 1536);

    // JSON round-trip preserves full character_dataset state cleanly.
    let json = serde_json::to_string_pretty(&proj).expect("serialize project");
    let decoded: Project = serde_json::from_str(&json).expect("deserialize project");
    assert_eq!(decoded.work_items[0].kind, WorkItemKind::CharacterDataset);
    assert_eq!(
        decoded.work_items[0].tuning.character_dataset.trigger_word,
        "mira9k"
    );

    // Multi-architecture LoRA target detection & family labels.
    assert_eq!(
        crate::models::lora_train_target_adapter("black-forest-labs/FLUX.1-dev"),
        Some(ModelAdapter::Flux1)
    );
    assert_eq!(
        crate::models::lora_train_target_adapter("Tongyi-MAI/Z-Image"),
        Some(ModelAdapter::ZImage)
    );
    assert_eq!(
        crate::models::lora_train_target_adapter("Qwen/Qwen-Image"),
        Some(ModelAdapter::QwenImage)
    );
    assert_eq!(
        crate::models::lora_train_target_adapter("stabilityai/stable-diffusion-xl-base-1.0"),
        Some(ModelAdapter::Sdxl)
    );
    assert_eq!(
        crate::models::lora_train_family_label("stabilityai/stable-diffusion-xl-base-1.0"),
        "SDXL"
    );
    assert!(
        crate::models::lora_train_target_adapter("mflux-community/FLUX.1-dev-mlx-8bit").is_none()
    );

    // SDXL & FLUX.1-dev propagate IP-Adapter FaceID extras when enabled; FLUX.1-Kontext does not.
    let mut sdxl_char = WorkItem::new_character_dataset("char-sdxl", "SDXL Char");
    sdxl_char.select_model(
        "stabilityai/stable-diffusion-xl-base-1.0".to_owned(),
        Some(ModelAdapter::Sdxl),
    );
    sdxl_char.inputs.push(WorkInput::AssetFile {
        path: "assets/hero.png".to_owned(),
        role: InputRole::Reference,
    });
    sdxl_char.tuning.character_dataset.use_ip_adapter = true;
    sdxl_char.tuning.character_dataset.ip_adapter_scale = 0.7;
    sdxl_char.tuning.character_dataset.scoring_engine = CharacterScoringEngine::ArcFace;
    let mut p2 = Project::new("SDXL IP Test");
    p2.work_items.push(sdxl_char);
    let sdxl_q = p2
        .enqueue_character_shots_with_active(
            "char-sdxl",
            &CharacterRunMode::Stage1Anchors,
            &BTreeMap::new(),
        )
        .expect("sdxl stage 1 should enqueue");
    assert_eq!(
        sdxl_q[0].item.tuning.extra.get("ip_adapter_enabled"),
        Some(&serde_json::Value::Bool(true))
    );

    // Local LLM shot-list tailoring JSON parser handles fenced arrays, wrapped objects,
    // inverted delimiters (no panic), and enforces `{trigger}` on captions.
    let raw_tailored = "```json\n[{\"id\":\"s2-01\",\"prompt_body\":\"Close-up in neon alley, {outfit}.\",\"caption_template\":\"close-up in neon alley, {outfit}\",\"outfit_hint\":\"wearing a reflective cyber jacket\"}]\n```";
    let parsed = crate::prompt_expand::server::parse_tailored_shots_json(raw_tailored)
        .expect("should parse tailored shot JSON");
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].id, "s2-01");
    assert!(parsed[0].prompt_body.contains("neon alley"));
    assert!(parsed[0].caption_template.contains("{trigger}"));

    // Inverted delimiter strings must never panic in any character LLM/VLM JSON parser.
    assert!(crate::prompt_expand::server::parse_tailored_shots_json("] [").is_err());
    let _ = crate::prompt_expand::vision::parse_character_hero_analysis("} {");
    assert!(crate::prompt_expand::vision::parse_vision_consistency_judgment("} {").is_none());
    // Vision consistency parser accepts stringified scores and rejects non-finite values.
    let (str_score, note) = crate::prompt_expand::vision::parse_vision_consistency_judgment(
        r#"{"score":"0.84","note":"same face"}"#,
    )
    .expect("should parse stringified score");
    assert!((str_score - 0.84).abs() < 1e-4);
    assert_eq!(note, "same face");
    assert!(
        crate::prompt_expand::vision::parse_vision_consistency_judgment(r#"{"score":"NaN"}"#)
            .is_none()
    );

    // Expanded shots must clear `tuning.character_dataset` (preventing O(N^2) JSON/bundle bloat).
    assert!(sdxl_q[0].item.tuning.character_dataset.is_default());

    // Direct enqueue_work_item_with_active rejects unexpanded CharacterDataset items.
    assert!(
        p2.enqueue_work_item_with_active("char-sdxl", &BTreeMap::new())
            .is_none()
    );

    // Threshold relaxation stays monotonic even at lower bound min_identity_score = 0.15.
    let mut low_cfg = CharacterDatasetConfig {
        min_identity_score: 0.15,
        ..CharacterDatasetConfig::default()
    };
    low_cfg.sanitize();
    let prof_shot = low_cfg
        .shots
        .iter()
        .find(|s| s.category == CharacterShotCategory::Profile)
        .unwrap();
    assert!(low_cfg.effective_threshold_for_shot(prof_shot) <= low_cfg.min_identity_score);

    // Whole-word trigger phrase matching must not swallow class_token on partial substring match.
    low_cfg.trigger_word = "roman".to_owned();
    low_cfg.class_token = "man".to_owned();
    assert_eq!(low_cfg.effective_trigger_phrase(), "roman man");

    // Switching Dataset Pack while Keep Signature Outfit is ON retains outfit hints when toggled OFF later.
    low_cfg.keep_signature_outfit = true;
    low_cfg.apply_pack_preset(CharacterPackSize::Compact12);
    low_cfg.keep_signature_outfit = false;
    let s2_01 = low_cfg.shots.iter().find(|s| s.id == "s2-01").unwrap();
    assert!(!s2_01.outfit_hint.trim().is_empty());

    // FLUX.1-dev propagates IP-Adapter while FLUX.1-Kontext does not, and Kontext exact-yaw
    // routing prefers `profile_right` over `profile_left`.
    let mut f1_dev = WorkItem::new_character_dataset("char-f1", "FLUX1 Dev");
    f1_dev.select_model(
        "black-forest-labs/FLUX.1-dev".to_owned(),
        Some(ModelAdapter::Flux1),
    );
    f1_dev.inputs.push(WorkInput::AssetFile {
        path: "assets/hero.png".to_owned(),
        role: InputRole::Reference,
    });
    f1_dev.tuning.character_dataset.use_ip_adapter = true;
    f1_dev.tuning.character_dataset.candidates_per_shot = 2;
    let mut p_f1 = Project::new("FLUX1 Test");
    p_f1.work_items.push(f1_dev);
    let all_q = p_f1
        .enqueue_character_shots_with_active(
            "char-f1",
            &CharacterRunMode::AllEnabled,
            &BTreeMap::new(),
        )
        .expect("AllEnabled should enqueue");
    // Stage 1 anchors stay K=1 (8 shots), Stage 2 uses K=2 (20*2 = 40) -> 48 total.
    assert_eq!(all_q.len(), 48);
    assert_eq!(
        all_q[0].item.tuning.extra.get("ip_adapter_enabled"),
        Some(&serde_json::Value::Bool(true))
    );

    let mut kontext = WorkItem::new_character_dataset("char-k", "Kontext Char");
    kontext.select_model(
        "black-forest-labs/FLUX.1-Kontext-dev".to_owned(),
        Some(ModelAdapter::Flux1),
    );
    kontext.inputs.push(WorkInput::AssetFile {
        path: "assets/hero.png".to_owned(),
        role: InputRole::Reference,
    });
    kontext.tuning.character_dataset.use_ip_adapter = true;
    let mut p_k = Project::new("Kontext Test");
    let rec_pl = p_k.record_output(
        "outputs/pl.png".to_owned(),
        10,
        WorkItem::new_image("w1", "PL"),
        vec![],
    );
    let rec_pr = p_k.record_output(
        "outputs/pr.png".to_owned(),
        10,
        WorkItem::new_image("w2", "PR"),
        vec![],
    );
    kontext.tuning.character_dataset.record_candidate(
        "s1-profile",
        rec_pl.id.clone(),
        "outputs/pl.png".to_owned(),
        1,
    );
    kontext
        .tuning
        .character_dataset
        .toggle_anchor_promotion("s1-profile", &rec_pl.id);
    if let Some(c) = kontext
        .tuning
        .character_dataset
        .candidates
        .get_mut("s1-profile")
        .and_then(|v| v.first_mut())
    {
        c.yaw_bucket = Some("profile_left".to_owned());
    }
    kontext.tuning.character_dataset.record_candidate(
        "s1-3q-left",
        rec_pr.id.clone(),
        "outputs/pr.png".to_owned(),
        2,
    );
    kontext
        .tuning
        .character_dataset
        .toggle_anchor_promotion("s1-3q-left", &rec_pr.id);
    if let Some(c) = kontext
        .tuning
        .character_dataset
        .candidates
        .get_mut("s1-3q-left")
        .and_then(|v| v.first_mut())
    {
        c.yaw_bucket = Some("profile_right".to_owned());
    }
    p_k.work_items.push(kontext);
    let k_q = p_k
        .enqueue_character_shots_with_active(
            "char-k",
            &CharacterRunMode::SingleShot {
                shot_id: "s2-04".to_owned(), // expected_yaw = profile_right
                reroll_seed: true,
            },
            &BTreeMap::new(),
        )
        .expect("Kontext single shot should enqueue");
    assert!(!k_q[0].item.tuning.extra.contains_key("ip_adapter_enabled"));
    assert!(matches!(
        &k_q[0].item.inputs[0],
        WorkInput::OutputRef { output_id, .. } if output_id == &rec_pr.id
    ));

    // Path traversal in character_dataset.candidates.rel_path is rejected by validate().
    let mut bad_proj = Project::new("Traversal Test");
    let mut bad_ch = WorkItem::new_character_dataset("char-bad", "Bad");
    bad_ch.tuning.character_dataset.record_candidate(
        "s1-front",
        "out-bad".to_owned(),
        "../outside.png".to_owned(),
        1,
    );
    bad_proj.work_items.push(bad_ch);
    assert!(bad_proj.validate().is_err());

    // Qwen-Image-2.1 is MultiRef for Character Studio but not supported by Qwen-Image v1 LoRA trainer.
    assert_eq!(
        crate::models::character_reference_support(ModelAdapter::QwenImage, "Qwen/Qwen-Image-2.1"),
        crate::models::ReferenceSupport::MultiRef
    );
    assert!(crate::models::lora_train_target_adapter("Qwen/Qwen-Image-2.1").is_none());
}

#[test]
fn character_dataset_manual_curation_anchors_presets_and_pruning() {
    let mut wi = WorkItem::new_character_dataset("char-curate", "Curate");
    wi.select_model(
        "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
        Some(ModelAdapter::Flux2KleinKv),
    );
    let cfg = &mut wi.tuning.character_dataset;
    cfg.min_identity_score = 0.45;

    // 1. Single-anchor-per-shot enforcement + manual curation lock survives apply_best_of_k_selection.
    cfg.record_candidate("s1-front", "a1".to_owned(), "outputs/a1.png".to_owned(), 1);
    cfg.record_candidate("s1-front", "a2".to_owned(), "outputs/a2.png".to_owned(), 2);
    assert!(cfg.toggle_anchor_promotion("s1-front", "a1"));
    assert!(cfg.candidates["s1-front"][0].promoted_anchor);
    // Explicitly picking #2 keeps #1 anchored until user explicitly moves anchor to #2.
    cfg.set_candidate_selected("s1-front", "a2", true);
    assert!(cfg.candidates["s1-front"][0].promoted_anchor);
    assert!(!cfg.candidates["s1-front"][0].selected);
    assert!(cfg.candidates["s1-front"][1].selected);
    // Higher score on #1 must NOT reset manual pick #2 during Best-of-K.
    if let Some(list) = cfg.candidates.get_mut("s1-front") {
        list[0].identity_score = Some(0.95);
        list[1].identity_score = Some(0.72);
    }
    cfg.apply_best_of_k_selection();
    assert!(!cfg.candidates["s1-front"][0].selected);
    assert!(cfg.candidates["s1-front"][1].selected);
    // Explicitly promoting #2 cleanly un-anchors #1 (at most 1 anchor per shot).
    assert!(cfg.toggle_anchor_promotion("s1-front", "a2"));
    assert!(!cfg.candidates["s1-front"][0].promoted_anchor);
    assert!(cfg.candidates["s1-front"][1].promoted_anchor);

    // 2. Manual Skip survives Best-of-K and new background candidates; unlocked shot still auto-picks.
    cfg.record_candidate("s2-01", "b1".to_owned(), "outputs/b1.png".to_owned(), 10);
    cfg.set_candidate_selected("s2-01", "b1", false);
    cfg.record_candidate("s2-01", "b2".to_owned(), "outputs/b2.png".to_owned(), 11);
    assert!(
        !cfg.candidates["s2-01"][1].selected,
        "new candidate must not un-skip a manually skipped shot"
    );
    if let Some(list) = cfg.candidates.get_mut("s2-01") {
        list[0].identity_score = Some(0.88);
        list[1].identity_score = Some(0.91);
    }
    cfg.record_candidate("s2-02", "c1".to_owned(), "outputs/c1.png".to_owned(), 20);
    cfg.record_candidate("s2-02", "c2".to_owned(), "outputs/c2.png".to_owned(), 21);
    if let Some(list) = cfg.candidates.get_mut("s2-02") {
        list[0].identity_score = Some(0.60);
        list[1].identity_score = Some(0.86);
    }
    cfg.apply_best_of_k_selection();
    assert!(cfg.candidates["s2-01"].iter().all(|c| !c.selected));
    assert!(!cfg.candidates["s2-02"][0].selected);
    assert!(cfg.candidates["s2-02"][1].selected);

    // 3. Disabling a generated shot never causes stage*_generated > stage*_enabled.
    if let Some(s1) = cfg.shots.iter_mut().find(|s| s.id == "s1-front") {
        s1.enabled = false;
    }
    let cov = cfg.coverage_summary();
    assert!(cov.stage1_generated <= cov.stage1_enabled);
    if let Some(s1) = cfg.shots.iter_mut().find(|s| s.id == "s1-front") {
        s1.enabled = true;
    }

    // 4. Small-face eligibility excludes unscored and already-polished candidates.
    assert!(cfg.small_face_eligible_candidates().is_empty());
    if let Some(list) = cfg.candidates.get_mut("s2-02") {
        list[1].face_detected = true;
        list[1].face_px = 92;
    }
    assert_eq!(cfg.small_face_eligible_candidates().len(), 1);
    if let Some(list) = cfg.candidates.get_mut("s2-02") {
        list[1].polished = true;
    }
    assert!(cfg.small_face_eligible_candidates().is_empty());

    // 5. Pack & domain presets preserve customized shots & no-op on re-click.
    cfg.keep_signature_outfit = true;
    cfg.apply_domain_preset(CharacterDomainPreset::Photorealistic); // already active -> no-op
    assert!(cfg.keep_signature_outfit);
    if let Some(s2) = cfg.shots.iter_mut().find(|s| s.id == "s2-01") {
        s2.prompt_body = "Custom tailored prompt".to_owned();
    }
    cfg.apply_pack_preset(CharacterPackSize::Compact12);
    assert_eq!(
        cfg.shots
            .iter()
            .find(|s| s.id == "s2-01")
            .unwrap()
            .prompt_body,
        "Custom tailored prompt"
    );

    // 6. Candidate removal, renumbering/fallback selection, custom shot deletion, and deleted-output pruning.
    // Exact scenario: 3 candidates [#1, #2 (anchored), #3] -> delete #3 -> delete #1 -> #2 shifts to #1 and stays anchored & kept.
    cfg.record_candidate(
        "s1-3q-left",
        "m1".to_owned(),
        "outputs/m1.png".to_owned(),
        31,
    );
    cfg.record_candidate(
        "s1-3q-left",
        "m2".to_owned(),
        "outputs/m2.png".to_owned(),
        32,
    );
    cfg.record_candidate(
        "s1-3q-left",
        "m3".to_owned(),
        "outputs/m3.png".to_owned(),
        33,
    );
    assert!(cfg.toggle_anchor_promotion("s1-3q-left", "m2"));
    cfg.set_candidate_selected("s1-3q-left", "m2", true);
    assert!(cfg.remove_candidate("s1-3q-left", "m3"));
    assert_eq!(cfg.candidates["s1-3q-left"].len(), 2);
    assert_eq!(cfg.candidates["s1-3q-left"][1].output_id, "m2");
    assert!(cfg.candidates["s1-3q-left"][1].promoted_anchor);
    assert!(cfg.candidates["s1-3q-left"][1].selected);
    // Delete #1 -> #2 shifts down to index 0 (#1) and stays anchored & selected (never deleted!).
    assert!(cfg.remove_candidate("s1-3q-left", "m1"));
    assert_eq!(cfg.candidates["s1-3q-left"].len(), 1);
    assert_eq!(cfg.candidates["s1-3q-left"][0].output_id, "m2");
    assert!(cfg.candidates["s1-3q-left"][0].promoted_anchor);
    assert!(cfg.candidates["s1-3q-left"][0].selected);

    // Deleting the selected #1 when #2 is anchored restores selection onto #2 as it shifts to #1.
    cfg.record_candidate(
        "s1-profile",
        "p1".to_owned(),
        "outputs/p1.png".to_owned(),
        41,
    );
    cfg.record_candidate(
        "s1-profile",
        "p2".to_owned(),
        "outputs/p2.png".to_owned(),
        42,
    );
    assert!(cfg.toggle_anchor_promotion("s1-profile", "p2"));
    cfg.set_candidate_selected("s1-profile", "p1", true);
    assert!(cfg.remove_candidate("s1-profile", "p1"));
    assert_eq!(cfg.candidates["s1-profile"].len(), 1);
    assert_eq!(cfg.candidates["s1-profile"][0].output_id, "p2");
    assert!(cfg.candidates["s1-profile"][0].promoted_anchor);
    assert!(cfg.candidates["s1-profile"][0].selected);

    assert!(cfg.remove_candidate("s1-front", "a1"));
    assert_eq!(cfg.candidates["s1-front"].len(), 1);
    assert!(cfg.prune_missing_outputs(&["c2".to_owned()], &[]));
    assert_eq!(cfg.candidates["s2-02"].len(), 1);
    assert!(cfg.candidates["s2-02"][0].selected);
    cfg.shots.push(CharacterShotSpec {
        id: "s2-custom-1".to_owned(),
        label: "Custom Shot 1".to_owned(),
        ..CharacterShotSpec::default()
    });
    assert!(cfg.remove_custom_shot("s2-custom-1"));
    assert!(!cfg.shots.iter().any(|s| s.id == "s2-custom-1"));

    // Duplicate or empty shot IDs (e.g. copy-pasted in Advanced JSON) are cleanly deduplicated
    // without touching the first occurrence's ID or clobbering user labels.
    cfg.shots.push(CharacterShotSpec {
        id: "s2-custom-9".to_owned(),
        label: "Right Profile Full-Body".to_owned(),
        ..CharacterShotSpec::default()
    });
    cfg.shots.push(CharacterShotSpec {
        id: "s2-custom-9".to_owned(),
        label: "3/4 Right Full-Body".to_owned(),
        ..CharacterShotSpec::default()
    });
    cfg.shots.push(CharacterShotSpec {
        id: "   ".to_owned(),
        label: "Blank ID Shot".to_owned(),
        ..CharacterShotSpec::default()
    });
    cfg.sanitize();
    let custom_ids: Vec<&str> = cfg
        .shots
        .iter()
        .filter(|s| s.id.starts_with("s2-custom-"))
        .map(|s| s.id.as_str())
        .collect();
    assert_eq!(
        custom_ids,
        vec!["s2-custom-9", "s2-custom-1", "s2-custom-2"]
    );
    let unique_count: std::collections::BTreeSet<&str> =
        cfg.shots.iter().map(|s| s.id.as_str()).collect();
    assert_eq!(unique_count.len(), cfg.shots.len());
    assert!(
        cfg.shots
            .iter()
            .any(|s| s.id == "s2-custom-1" && s.label == "3/4 Right Full-Body")
    );
    // Clean up test custom shots so Stage 2 shot counts below remain deterministic.
    cfg.shots.retain(|s| !s.id.starts_with("s2-custom-"));

    // 7. AllEnabled honors use_turnaround_grid_stage1 (1 grid job + enabled Stage 2 shots).
    let mut proj = Project::new("Grid AllEnabled");
    wi.inputs.push(WorkInput::AssetFile {
        path: "assets/hero.png".to_owned(),
        role: InputRole::Reference,
    });
    wi.tuning.character_dataset.use_turnaround_grid_stage1 = true;
    proj.work_items.push(wi);
    let all_q = proj
        .enqueue_character_shots_with_active(
            "char-curate",
            &CharacterRunMode::AllEnabled,
            &BTreeMap::new(),
        )
        .expect("AllEnabled with 2x2 grid should succeed");
    assert_eq!(all_q.len(), 1 + 12);
    assert_eq!(
        all_q[0].character_shot_id.as_deref(),
        Some("__turnaround_grid__")
    );

    // 8. Promoting all 6 Stage 1 anchors (including right-facing 3/4 & profile) prioritizes
    //    right-facing anchors on right-facing Stage 2 shots under the 4-reference MultiRef cap.
    let mut right_proj = Project::new("Six Anchors MultiRef");
    let mut r_wi = WorkItem::new_character_dataset("char-six", "Six Anchors");
    r_wi.select_model(
        "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
        Some(ModelAdapter::Flux2KleinKv),
    );
    r_wi.inputs.push(WorkInput::AssetFile {
        path: "assets/hero.png".to_owned(),
        role: InputRole::Reference,
    });
    let anchor_ids = [
        "s1-front",
        "s1-3q-left",
        "s1-3q-right",
        "s1-profile",
        "s1-profile-right",
        "s1-fullbody",
    ];
    let mut rec_by_shot = BTreeMap::new();
    for sid in anchor_ids {
        let rec = right_proj.record_output(
            format!("outputs/{sid}.png"),
            512,
            WorkItem::new_image(sid, sid),
            Vec::new(),
        );
        r_wi.tuning
            .character_dataset
            .record_candidate(sid, rec.id.clone(), rec.path.clone(), 1);
        assert!(
            r_wi.tuning
                .character_dataset
                .toggle_anchor_promotion(sid, &rec.id)
        );
        rec_by_shot.insert(sid, rec.id);
    }
    right_proj.work_items.push(r_wi);
    let right_prof_q = right_proj
        .enqueue_character_shots_with_active(
            "char-six",
            &CharacterRunMode::SingleShot {
                shot_id: "s2-04".to_owned(), // expected_yaw = profile_right
                reroll_seed: false,
            },
            &BTreeMap::new(),
        )
        .expect("right profile shot should enqueue");
    assert_eq!(right_prof_q[0].item.inputs.len(), 4);
    let ref_ids: Vec<&str> = right_prof_q[0]
        .item
        .inputs
        .iter()
        .filter_map(|inp| match inp {
            WorkInput::OutputRef { output_id, .. } => Some(output_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(ref_ids[0], rec_by_shot["s1-profile-right"]);
    assert!(ref_ids.contains(&rec_by_shot["s1-3q-right"].as_str()));
}

#[test]
fn story_work_item_schema_gap_fallbacks_and_1to1_character_updates() {
    let mut proj = Project::new("Story Project");
    let mut story = WorkItem::new_story("story-1", "Blackwood Manor");
    assert_eq!(story.kind, WorkItemKind::Story);
    assert_eq!(story.badge(), "STORY");
    assert_eq!(story.adapter, ModelAdapter::Story);
    assert!(story.has_model_selected());

    story.tuning.story.prose =
        "Elena explores a storm-lit gothic manor filled with dread, fear, and anger.".to_owned();
    story.tuning.story.pack_size = CharacterPackSize::Custom;
    story.tuning.story.custom_shot_count = 200;
    story.tuning.story.sanitize();
    assert_eq!(story.tuning.story.pack_size, CharacterPackSize::Custom);
    assert_eq!(story.tuning.story.custom_shot_count, 128);
    assert_eq!(story.tuning.story.target_stage2_shot_count(), 128);
    story.tuning.story.custom_shot_count = 80;
    story.tuning.story.sanitize();
    assert_eq!(story.tuning.story.custom_shot_count, 80);
    story.tuning.story.custom_shot_count = 0;
    story.tuning.story.sanitize();
    assert_eq!(story.tuning.story.custom_shot_count, 1);
    assert_eq!(story.tuning.story.target_stage2_shot_count(), 1);
    story.tuning.story.pack_size = CharacterPackSize::Compact12;
    story.tuning.story.domain_choice = StoryDomainChoice::Cinematic;
    story.tuning.story.outfit_policy = StoryOutfitPolicy::VaryOutfits;
    proj.work_items.push(story.clone());

    // Story work items are not directly enqueued into diffusion queues or seed variations.
    assert!(
        proj.enqueue_work_item_with_active("story-1", &BTreeMap::new())
            .is_none()
    );
    assert!(
        proj.enqueue_variations_with_active("story-1", &[1, 2], None, &BTreeMap::new())
            .is_none()
    );

    // JSON round-trip preserves StoryConfig cleanly.
    let json = serde_json::to_string_pretty(&proj).expect("serialize story project");
    let decoded: Project = serde_json::from_str(&json).expect("deserialize story project");
    assert_eq!(decoded.work_items[0].kind, WorkItemKind::Story);
    assert_eq!(
        decoded.work_items[0].tuning.story.prose,
        story.tuning.story.prose
    );

    // Building a CharacterDatasetConfig from a sparse synthesis fills gaps cleanly and includes all 6 Stage 1 anchors.
    let sparse_synth = StoryCharacterSynthesis {
        profile: StoryCharacterProfile {
            character_name: String::new(),
            trigger_word: String::new(),
            class_token: String::new(),
            inferred_domain: None,
            keep_signature_outfit: None,
            immutable_traits: String::new(),
            setting_summary: "Gothic cliffside horror manor".to_owned(),
            expression_palette: vec!["wide-eyed fear".to_owned(), "fierce anger".to_owned()],
            environments: vec!["candlelit hallway".to_owned()],
            outfits: Vec::new(),
            lighting_moods: vec!["flickering sconce".to_owned()],
            props_and_actions: Vec::new(),
            signature_concepts: Vec::new(),
            hero_portrait_prompt: "Clean studio portrait.".to_owned(),
        },
        stage2_shots: Vec::new(),
        synthesized_shots: 0,
        fallback_shots: 12,
        defaulted_fields: vec!["Character name".to_owned()],
    };
    let mut char_cfg = build_character_config_from_story(
        &story.tuning.story,
        "story-1",
        "Blackwood Manor",
        &sparse_synth,
    );
    assert_eq!(char_cfg.character_name, "Blackwood Manor");
    assert_eq!(char_cfg.trigger_word, "blackwoo9k");
    assert_eq!(char_cfg.class_token, "person");
    assert_eq!(char_cfg.domain, CharacterDomainPreset::Cinematic);
    assert!(!char_cfg.keep_signature_outfit);
    assert_eq!(
        char_cfg.source_story_work_item_id.as_deref(),
        Some("story-1")
    );
    let s1_ids: Vec<&str> = char_cfg
        .shots
        .iter()
        .filter(|s| s.stage == CharacterStage::Stage1Anchor)
        .map(|s| s.id.as_str())
        .collect();
    assert_eq!(
        s1_ids,
        vec![
            "s1-front",
            "s1-3q-left",
            "s1-3q-right",
            "s1-profile",
            "s1-profile-right",
            "s1-fullbody",
            "s1-fullbody-left",
            "s1-fullbody-right"
        ]
    );
    let s2_count = char_cfg
        .shots
        .iter()
        .filter(|s| s.stage == CharacterStage::Stage2Dataset)
        .count();
    assert_eq!(s2_count, 12);

    // Updating an existing 1:1 Character preserves Stage 1 candidates, curation locks, and LoRA links.
    char_cfg.linked_lora_work_item_id = Some("lora-99".to_owned());
    char_cfg.identity_summary = "VLM extracted freckles".to_owned();
    char_cfg.record_candidate(
        "s1-3q-right",
        "out-r".to_owned(),
        "outputs/r.png".to_owned(),
        105,
    );
    char_cfg.toggle_anchor_promotion("s1-3q-right", "out-r");
    let updated_synth = StoryCharacterSynthesis {
        profile: StoryCharacterProfile {
            character_name: "Elena Ward".to_owned(),
            trigger_word: "elena9k".to_owned(),
            class_token: "woman".to_owned(),
            setting_summary: "Storm-lit gothic horror".to_owned(),
            ..StoryCharacterProfile::default()
        },
        stage2_shots: vec![CharacterShotSpec {
            id: "s2-01".to_owned(),
            label: "Fearful Hallway Close-Up".to_owned(),
            prompt_body: "Tight close-up with startled fear in candlelit hallway, {outfit}."
                .to_owned(),
            caption_template: "{trigger}, close-up, startled fear, {outfit}, candlelit hallway"
                .to_owned(),
            outfit_hint: "wearing a dark waxed field coat".to_owned(),
            ..CharacterShotSpec::default()
        }],
        synthesized_shots: 1,
        fallback_shots: 0,
        defaulted_fields: Vec::new(),
    };
    apply_story_synthesis_to_character(
        &mut char_cfg,
        &story.tuning.story,
        "story-1",
        "Blackwood Manor",
        &updated_synth,
    );
    assert_eq!(char_cfg.character_name, "Elena Ward");
    assert_eq!(char_cfg.trigger_word, "elena9k");
    assert_eq!(char_cfg.identity_summary, "VLM extracted freckles");
    assert_eq!(
        char_cfg.linked_lora_work_item_id.as_deref(),
        Some("lora-99")
    );
    assert!(char_cfg.candidates["s1-3q-right"][0].promoted_anchor);
    assert!(
        char_cfg
            .shots
            .iter()
            .any(|s| s.id == "s2-01" && s.label == "Fearful Hallway Close-Up")
    );
}

#[test]
fn find_unlinked_outputs_protects_all_work_item_links_and_scopes_to_folders() {
    let mut proj = Project::new("Unlinked Cleanup");

    // 1. Live Image work item with 3 runs:
    //    - run 1: referenced by Video work item via OutputRef -> LINKED
    //    - run 2: superseded and unreferenced -> UNLINKED
    //    - run 3: latest output of img-1 -> LINKED
    let img_wi = WorkItem::new_image("img-1", "Hero Base");
    let rec_img_1 = proj.record_output("outputs/img1.png".to_owned(), 100, img_wi.clone(), vec![]);
    let rec_img_2 = proj.record_output("outputs/img2.png".to_owned(), 200, img_wi.clone(), vec![]);
    let rec_img_3 = proj.record_output("outputs/img3.png".to_owned(), 300, img_wi.clone(), vec![]);

    let mut vid_wi = WorkItem::new_video("vid-1", "Clip");
    vid_wi.inputs.push(WorkInput::OutputRef {
        output_id: rec_img_1.id.clone(),
        role: InputRole::FirstFrame,
    });

    // 2. Trained LoRA `.safetensors` attached via `tuning.loras` on another Image item -> LINKED.
    let lora_wi = WorkItem::new_lora_train("lora-1", "Style LoRA");
    let rec_lora_old = proj.record_output(
        "outputs/lora_v1.safetensors".to_owned(),
        400,
        lora_wi.clone(),
        vec![],
    );
    let rec_lora_latest = proj.record_output(
        "outputs/lora_v2.safetensors".to_owned(),
        500,
        lora_wi.clone(),
        vec![],
    );
    let mut img_using_lora = WorkItem::new_image("img-lora", "Styled");
    img_using_lora
        .tuning
        .loras
        .push(LoraConfig::new(&rec_lora_old.path));

    // 3. CharacterDataset work item with promoted anchor (LINKED), selected candidate (LINKED),
    //    and 2 unselected/unpromoted rejected candidates (UNLINKED) filed in a folder + subfolder.
    let folder_id = proj.outputs_tree.create_folder(None, "Char Dataset");
    let sub_folder_id = proj.outputs_tree.create_folder(Some(&folder_id), "Stage 2");
    let mut char_wi = WorkItem::new_character_dataset("char-1", "Elena");
    let rec_s1_anchor = proj.record_output_into_folder(
        "outputs/s1_anchor.png".to_owned(),
        111,
        char_wi.clone(),
        vec![],
        vec![],
        None,
        Some(&folder_id),
    );
    let rec_s2_kept = proj.record_output_into_folder(
        "outputs/s2_kept.png".to_owned(),
        222,
        char_wi.clone(),
        vec![],
        vec![],
        None,
        Some(&sub_folder_id),
    );
    let rec_s2_reject_1 = proj.record_output_into_folder(
        "outputs/s2_reject1.png".to_owned(),
        333,
        char_wi.clone(),
        vec![],
        vec![],
        None,
        Some(&sub_folder_id),
    );
    let rec_s2_reject_2 = proj.record_output_into_folder(
        "outputs/s2_reject2.png".to_owned(),
        444,
        char_wi.clone(),
        vec![],
        vec![],
        None,
        Some(&folder_id),
    );
    char_wi.tuning.character_dataset.record_candidate(
        "s1-front",
        rec_s1_anchor.id.clone(),
        rec_s1_anchor.path.clone(),
        1,
    );
    // Explicitly unselect `s1-front` from LoRA while promoting it as an anchor -> still LINKED!
    char_wi
        .tuning
        .character_dataset
        .set_candidate_selected("s1-front", &rec_s1_anchor.id, false);
    char_wi
        .tuning
        .character_dataset
        .toggle_anchor_promotion("s1-front", &rec_s1_anchor.id);

    char_wi.tuning.character_dataset.record_candidate(
        "s2-01",
        rec_s2_kept.id.clone(),
        rec_s2_kept.path.clone(),
        10,
    );
    char_wi.tuning.character_dataset.record_candidate(
        "s2-01",
        rec_s2_reject_1.id.clone(),
        rec_s2_reject_1.path.clone(),
        11,
    );
    char_wi.tuning.character_dataset.record_candidate(
        "s2-02",
        rec_s2_reject_2.id.clone(),
        rec_s2_reject_2.path.clone(),
        12,
    );
    char_wi
        .tuning
        .character_dataset
        .set_candidate_selected("s2-02", &rec_s2_reject_2.id, false);

    // 4. Orphaned output from a deleted work item + untracked disk file + queued input output.
    let deleted_wi = WorkItem::new_image("deleted-wi", "Old");
    let rec_orphan = proj.record_output(
        "outputs/orphan.png".to_owned(),
        600,
        deleted_wi.clone(),
        vec![],
    );
    let rec_queued_ref =
        proj.record_output("outputs/queued_ref.png".to_owned(), 700, deleted_wi, vec![]);
    let mut queued_wi = WorkItem::new_image("img-q", "Queued");
    queued_wi.inputs.push(WorkInput::OutputRef {
        output_id: rec_queued_ref.id.clone(),
        role: InputRole::Reference,
    });
    proj.queued_items.push(QueuedWorkItem {
        id: "q-1".to_owned(),
        source_work_item_id: "img-q".to_owned(),
        item: queued_wi,
        upstream_snapshots: Vec::new(),
        linked_queue_deps: BTreeMap::new(),
        variation_of: None,
        variation_batch_id: None,
        variation_index: None,
        character_shot_id: None,
    });

    proj.work_items = vec![img_wi, vid_wi, lora_wi, img_using_lora, char_wi];
    let disk_outputs = vec!["outputs/untracked.png".to_owned()];

    // Whole Outputs scan: finds img2, s2_reject1, s2_reject2, orphan, untracked (5 unlinked)
    // and preserves img1, img3, lora_v1, lora_v2, s1_anchor, s2_kept, queued_ref (7 linked).
    let (all_unlinked, all_linked_kept) =
        proj.find_unlinked_outputs(None, &disk_outputs, &BTreeMap::new(), &BTreeMap::new());
    let all_paths: Vec<&str> = all_unlinked.iter().map(|u| u.rel_path.as_str()).collect();
    assert_eq!(all_linked_kept, 7);
    assert_eq!(all_paths.len(), 5);
    assert!(all_paths.contains(&rec_img_2.path.as_str()));
    assert!(all_paths.contains(&rec_s2_reject_1.path.as_str()));
    assert!(all_paths.contains(&rec_s2_reject_2.path.as_str()));
    assert!(all_paths.contains(&rec_orphan.path.as_str()));
    assert!(all_paths.contains(&"outputs/untracked.png"));
    assert!(!all_paths.contains(&rec_img_1.path.as_str()));
    assert!(!all_paths.contains(&rec_img_3.path.as_str()));
    assert!(!all_paths.contains(&rec_lora_old.path.as_str()));
    assert!(!all_paths.contains(&rec_lora_latest.path.as_str()));
    assert!(!all_paths.contains(&rec_s1_anchor.path.as_str()));
    assert!(!all_paths.contains(&rec_s2_kept.path.as_str()));
    assert!(!all_paths.contains(&rec_queued_ref.path.as_str()));

    // Folder scan (`Char Dataset`, including nested `Stage 2` subfolder):
    // finds ONLY s2_reject1 + s2_reject2 (2 unlinked) and preserves s1_anchor + s2_kept (2 linked).
    let (folder_unlinked, folder_linked_kept) = proj.find_unlinked_outputs(
        Some(&folder_id),
        &disk_outputs,
        &BTreeMap::new(),
        &BTreeMap::new(),
    );
    let folder_paths: Vec<&str> = folder_unlinked
        .iter()
        .map(|u| u.rel_path.as_str())
        .collect();
    assert_eq!(folder_linked_kept, 2);
    assert_eq!(folder_paths.len(), 2);
    assert!(folder_paths.contains(&rec_s2_reject_1.path.as_str()));
    assert!(folder_paths.contains(&rec_s2_reject_2.path.as_str()));
}

#[test]
fn character_model_profiles_fullbody_side_anchors_and_concept_tags_work_anti_bleed() {
    let mut proj = Project::new("Character Tailoring Test");
    let mut wi = WorkItem::new_character_dataset("char-tailor", "Mira Studio");
    wi.inputs.push(WorkInput::AssetFile {
        path: "assets/hero.png".to_owned(),
        role: InputRole::Reference,
    });
    wi.tuning.character_dataset.trigger_word = "mira9k".to_owned();
    wi.tuning.character_dataset.class_token = "woman".to_owned();
    wi.tuning
        .character_dataset
        .apply_pack_preset(CharacterPackSize::Comprehensive32);

    // 1. Model-aware tailoring differentiates FLUX.2-klein Base vs Distilled (steps, CFG, negative, detail cues).
    wi.select_model(
        "black-forest-labs/FLUX.2-klein-base-9B".to_owned(),
        Some(ModelAdapter::Flux2KleinKv),
    );
    assert_eq!(wi.tuning.steps, 45);
    assert_eq!(wi.tuning.guidance_scale, Some(4.5));
    assert_eq!(wi.tuning.max_reference_dim, Some(1024));

    let base_neg = wi.tuning.character_dataset.effective_negative_prompt(
        ModelAdapter::Flux2KleinKv,
        "black-forest-labs/FLUX.2-klein-base-9B",
    );
    assert!(base_neg.contains("clumped hair"));
    let kv_neg = wi.tuning.character_dataset.effective_negative_prompt(
        ModelAdapter::Flux2KleinKv,
        "black-forest-labs/FLUX.2-klein-9b-kv",
    );
    assert!(kv_neg.is_empty());

    let s2_01 = wi
        .tuning
        .character_dataset
        .shots
        .iter()
        .find(|s| s.id == "s2-01")
        .unwrap()
        .clone();
    let base_prompt = wi.tuning.character_dataset.compose_shot_prompt(
        ModelAdapter::Flux2KleinKv,
        "black-forest-labs/FLUX.2-klein-base-9B",
        &s2_01,
        2,
    );
    let kv_prompt = wi.tuning.character_dataset.compose_shot_prompt(
        ModelAdapter::Flux2KleinKv,
        "black-forest-labs/FLUX.2-klein-9b-kv",
        &s2_01,
        2,
    );
    assert!(base_prompt.contains("distinct individual hair strands"));
    assert!(!kv_prompt.contains("distinct individual hair strands"));

    // 2. Signature Concept Tag (`mira9k_shoes`) enforces anti-bleed separation & contrast balance.
    let tag_id = wi.tuning.character_dataset.add_concept_tag();
    let tag = wi
        .tuning
        .character_dataset
        .concept_tags
        .iter_mut()
        .find(|t| t.id == tag_id)
        .unwrap();
    tag.trigger_token = "mira9k_shoes".to_owned();
    tag.visual_description = "tan suede ankle boots with stacked wooden heels".to_owned();
    tag.caption_phrase = "wearing mira9k_shoes".to_owned();
    tag.scope = ConceptVisibilityScope::FullBody;
    tag.target_coverage = 0.75;
    tag.anchor_in_stage1 = true;
    tag.reference_input = Some(WorkInput::AssetFile {
        path: "assets/signature-footwear.png".to_owned(),
        role: InputRole::Reference,
    });
    wi.tuning.character_dataset.assign_concept_tags_to_shots();

    let (s1_tagged, s2_tagged, s2_contrast) =
        wi.tuning.character_dataset.concept_tag_coverage(&tag_id);
    assert_eq!(s1_tagged, 3); // s1-fullbody, s1-fullbody-left, s1-fullbody-right
    assert!(
        s2_tagged > 0 && s2_contrast > 0,
        "must have both tagged and contrast shots"
    );

    let tagged_s2 = wi
        .tuning
        .character_dataset
        .shots
        .iter()
        .find(|s| s.stage == CharacterStage::Stage2Dataset && s.concept_tag_ids.contains(&tag_id))
        .unwrap()
        .clone();
    let contrast_s2 = wi
        .tuning
        .character_dataset
        .shots
        .iter()
        .find(|s| {
            s.stage == CharacterStage::Stage2Dataset
                && s.category == CharacterShotCategory::FullBody
                && !s.concept_tag_ids.contains(&tag_id)
        })
        .unwrap()
        .clone();

    // Tagged shot: visual description in prompt ONLY; `wearing mira9k_shoes` in caption ONLY; conflicting footwear stripped!
    let tagged_prompt = wi.tuning.character_dataset.compose_shot_prompt(
        ModelAdapter::Flux2KleinKv,
        "black-forest-labs/FLUX.2-klein-base-9B",
        &tagged_s2,
        3,
    );
    let tagged_caption = wi
        .tuning
        .character_dataset
        .build_anti_bleed_caption(&tagged_s2);
    assert!(tagged_prompt.contains("tan suede ankle boots with stacked wooden heels"));
    assert!(!tagged_prompt.contains("mira9k_shoes"));
    assert!(tagged_caption.contains("wearing mira9k_shoes"));
    assert!(!tagged_caption.contains("wooden heels"));
    assert!(!tagged_caption.contains("tan suede"));

    // Contrast shot: no `mira9k_shoes` token and no signature footwear visual description.
    let contrast_prompt = wi.tuning.character_dataset.compose_shot_prompt(
        ModelAdapter::Flux2KleinKv,
        "black-forest-labs/FLUX.2-klein-base-9B",
        &contrast_s2,
        3,
    );
    let contrast_caption = wi
        .tuning
        .character_dataset
        .build_anti_bleed_caption(&contrast_s2);
    assert!(!contrast_prompt.contains("wooden heels"));
    assert!(!contrast_caption.contains("mira9k_shoes"));

    // 3. Full-body side-profile anchor routing + per-tag reference photo attached ONLY to tagged shots.
    let anchor_ids = [
        "s1-front",
        "s1-3q-left",
        "s1-3q-right",
        "s1-profile",
        "s1-profile-right",
        "s1-fullbody",
        "s1-fullbody-left",
        "s1-fullbody-right",
    ];
    let mut rec_by_shot = BTreeMap::new();
    for sid in anchor_ids {
        let rec = proj.record_output(
            format!("outputs/{sid}.png"),
            512,
            WorkItem::new_image(sid, sid),
            Vec::new(),
        );
        wi.tuning
            .character_dataset
            .record_candidate(sid, rec.id.clone(), rec.path.clone(), 1);
        assert!(
            wi.tuning
                .character_dataset
                .toggle_anchor_promotion(sid, &rec.id)
        );
        rec_by_shot.insert(sid, rec.id);
    }
    // Ensure `s2-23` (FullBody, three_quarter_right) is tagged so we verify both right full-body anchor & footwear ref.
    if let Some(s23) = wi
        .tuning
        .character_dataset
        .shots
        .iter_mut()
        .find(|s| s.id == "s2-23")
        && !s23.concept_tag_ids.contains(&tag_id)
    {
        s23.concept_tag_ids.push(tag_id.clone());
    }
    proj.work_items.push(wi);

    let fb_right_q = proj
        .enqueue_character_shots_with_active(
            "char-tailor",
            &CharacterRunMode::SingleShot {
                shot_id: "s2-23".to_owned(),
                reroll_seed: false,
            },
            &BTreeMap::new(),
        )
        .expect("full-body right shot should enqueue");
    assert!(fb_right_q[0].item.negative_prompt.contains("clumped hair"));
    assert!(fb_right_q[0].item.inputs.iter().any(|inp| matches!(
        inp,
        WorkInput::AssetFile { path, .. } if path == "assets/signature-footwear.png"
    )));
    let fb_refs: Vec<&str> = fb_right_q[0]
        .item
        .inputs
        .iter()
        .filter_map(|inp| match inp {
            WorkInput::OutputRef { output_id, .. } => Some(output_id.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(fb_refs[0], rec_by_shot["s1-fullbody-right"]);

    // Contrast shot must NOT receive the footwear reference photo.
    let contrast_q = proj
        .enqueue_character_shots_with_active(
            "char-tailor",
            &CharacterRunMode::SingleShot {
                shot_id: contrast_s2.id.clone(),
                reroll_seed: false,
            },
            &BTreeMap::new(),
        )
        .expect("contrast full-body shot should enqueue");
    assert!(!contrast_q[0].item.inputs.iter().any(|inp| matches!(
        inp,
        WorkInput::AssetFile { path, .. } if path == "assets/signature-footwear.png"
    )));

    // 4. Path traversal in concept_tags[].reference_input is rejected by validate().
    let mut bad_proj = proj.clone();
    bad_proj.work_items[0].tuning.character_dataset.concept_tags[0].reference_input =
        Some(WorkInput::AssetFile {
            path: "../outside.png".to_owned(),
            role: InputRole::Reference,
        });
    assert!(bad_proj.validate().is_err());

    // 5. `strip_conflicting_footwear` cleans both comma and "and" footwear suffixes.
    assert_eq!(
        strip_conflicting_footwear(
            "wearing a tan trench coat over black trousers and leather boots"
        ),
        "wearing a tan trench coat over black trousers"
    );
    assert_eq!(
        strip_conflicting_footwear(
            "wearing a washed black denim jacket, grey tee, dark jeans, and suede boots"
        ),
        "wearing a washed black denim jacket, grey tee, and dark jeans"
    );
}

#[test]
fn custom_stage2_shot_count_procedural_generation_and_story_handoff() {
    use super::character_presets::build_default_shots_with_count;
    use std::collections::BTreeSet;

    // 1. Building 40 Stage 2 shots produces 8 Stage 1 anchors + 40 unique diverse Stage 2 shots.
    let shots_40 = build_default_shots_with_count(CharacterDomainPreset::Photorealistic, 40, false);
    let s1_40: Vec<&CharacterShotSpec> = shots_40
        .iter()
        .filter(|s| s.stage == CharacterStage::Stage1Anchor)
        .collect();
    let s2_40: Vec<&CharacterShotSpec> = shots_40
        .iter()
        .filter(|s| s.stage == CharacterStage::Stage2Dataset)
        .collect();
    assert_eq!(s1_40.len(), 8);
    assert_eq!(s2_40.len(), 40);
    assert_eq!(s2_40.first().unwrap().id, "s2-01");
    assert_eq!(s2_40.last().unwrap().id, "s2-40");

    // 2. 64 produces 8 + 64 = 72 unique shots, and override bounds clamp cleanly to 1..=128.
    let shots_64 = build_default_shots_with_count(CharacterDomainPreset::Photorealistic, 64, false);
    let s2_64: Vec<&CharacterShotSpec> = shots_64
        .iter()
        .filter(|s| s.stage == CharacterStage::Stage2Dataset)
        .collect();
    assert_eq!(s2_64.len(), 64);

    let shots_max =
        build_default_shots_with_count(CharacterDomainPreset::Photorealistic, 200, false);
    assert_eq!(
        shots_max
            .iter()
            .filter(|s| s.stage == CharacterStage::Stage2Dataset)
            .count(),
        128
    );

    let shots_min = build_default_shots_with_count(CharacterDomainPreset::Photorealistic, 0, false);
    let s2_min_count = shots_min
        .iter()
        .filter(|s| s.stage == CharacterStage::Stage2Dataset)
        .count();
    assert_eq!(s2_min_count, 1);

    let mut ids = BTreeSet::new();
    let mut seeds = BTreeSet::new();
    let mut prompts = BTreeSet::new();
    let mut yaws = BTreeSet::new();
    let mut procedural_full_body = 0usize;
    for s in &s2_64 {
        assert!(ids.insert(s.id.clone()), "duplicate id {}", s.id);
        assert!(seeds.insert(s.seed), "duplicate seed {}", s.seed);
        assert!(
            prompts.insert(s.prompt_body.clone()),
            "duplicate prompt on {}",
            s.id
        );
        assert!(s.width >= 512 && s.width <= 1536 && s.width % 16 == 0);
        assert!(s.height >= 512 && s.height <= 1536 && s.height % 16 == 0);
        assert!(
            s.caption_template.contains("{trigger}"),
            "missing {{trigger}} in {}",
            s.id
        );
        assert!(
            s.caption_template.contains("{outfit}"),
            "missing {{outfit}} in {}",
            s.id
        );
        assert!(
            s.prompt_body.contains("{outfit}"),
            "missing {{outfit}} in prompt_body for {}",
            s.id
        );
        yaws.insert(s.expected_yaw.clone());
        if s.id.as_str() >= "s2-33" && s.category == CharacterShotCategory::FullBody {
            procedural_full_body += 1;
        }
    }
    assert!(yaws.contains("front"));
    assert!(yaws.contains("three_quarter_left"));
    assert!(yaws.contains("three_quarter_right"));
    assert!(yaws.contains("profile_left"));
    assert!(yaws.contains("profile_right"));
    assert!(
        procedural_full_body >= 6,
        "procedural shots should maintain full-body coverage (got {procedural_full_body})"
    );

    // 3. `rebuild_stage2_for_count` is non-destructive and redistributes concept tags across 40 shots.
    let mut cfg = CharacterDatasetConfig::new_with_presets(
        "Claire Studio",
        CharacterDomainPreset::Photorealistic,
        CharacterPackSize::Standard20,
    );
    cfg.trigger_word = "claire9k".to_owned();
    cfg.class_token = "woman".to_owned();
    cfg.shots
        .iter_mut()
        .find(|s| s.id == "s2-01")
        .unwrap()
        .prompt_body = "Custom edited opener prompt, {outfit}.".to_owned();
    cfg.candidates.insert(
        "s2-01".to_owned(),
        vec![CharacterCandidateMetrics {
            output_id: "out-1".to_owned(),
            rel_path: "outputs/out-1.png".to_owned(),
            seed: 201,
            selected: true,
            ..Default::default()
        }],
    );
    cfg.manually_curated_shots.insert("s2-01".to_owned());
    let tag_id = cfg.add_concept_tag();
    cfg.concept_tags[0].trigger_token = "claire9k_jacket".to_owned();
    cfg.concept_tags[0].visual_description = "cropped olive canvas utility jacket".to_owned();
    cfg.concept_tags[0].caption_phrase = "wearing claire9k_jacket".to_owned();
    cfg.concept_tags[0].scope = ConceptVisibilityScope::UpperAndFullBody;
    cfg.concept_tags[0].target_coverage = 0.75;

    cfg.rebuild_stage2_for_count(40);
    assert_eq!(cfg.pack_size, CharacterPackSize::Custom);
    assert_eq!(cfg.custom_shot_count, 40);
    assert_eq!(cfg.stage2_shot_count(), 40);
    assert_eq!(cfg.shots.len(), 48);
    assert_eq!(
        cfg.shots
            .iter()
            .find(|s| s.id == "s2-01")
            .unwrap()
            .prompt_body,
        "Custom edited opener prompt, {outfit}."
    );
    assert!(cfg.candidates.contains_key("s2-01"));
    assert!(cfg.manually_curated_shots.contains("s2-01"));
    let (_, s2_tagged, s2_contrast) = cfg.concept_tag_coverage(&tag_id);
    assert!(s2_tagged > 0 && s2_contrast > 0);
    assert!(
        cfg.shots
            .iter()
            .any(|s| s.id.as_str() >= "s2-33" && s.concept_tag_ids.contains(&tag_id)),
        "concept tag should distribute into procedural slots s2-33..=s2-40"
    );

    // 4. Story -> Character config honors Custom(40) pack size end-to-end.
    let mut story_cfg = StoryConfig {
        pack_size: CharacterPackSize::Custom,
        custom_shot_count: 40,
        ..Default::default()
    };
    story_cfg.sanitize();
    assert!(story_cfg.compact_summary().contains("Custom (40)"));
    let synth = StoryCharacterSynthesis {
        profile: StoryCharacterProfile {
            character_name: "Claire".to_owned(),
            trigger_word: "claire9k".to_owned(),
            class_token: "woman".to_owned(),
            ..Default::default()
        },
        stage2_shots: Vec::new(),
        synthesized_shots: 0,
        fallback_shots: 40,
        defaulted_fields: Vec::new(),
    };
    let from_story = build_character_config_from_story(&story_cfg, "story-40", "Story 40", &synth);
    assert_eq!(from_story.pack_size, CharacterPackSize::Custom);
    assert_eq!(from_story.custom_shot_count, 40);
    assert_eq!(from_story.stage2_shot_count(), 40);
    assert_eq!(from_story.shots.len(), 48);
}

#[test]
fn concept_tag_reference_is_preserved_in_provenance_and_marks_output_linked() {
    let root = unique_temp_dir("concept-tag-provenance");
    let mut handle = Project::create(&root, "Concept Tag Prov").unwrap();
    let ref_rel = "assets/red_boots.png";
    let ref_abs = root.join(ref_rel);
    fs::create_dir_all(ref_abs.parent().unwrap()).unwrap();
    fs::write(&ref_abs, b"boots-ref-bytes").unwrap();

    let out_rel = "outputs/glasses.png";
    let out_abs = root.join(out_rel);
    fs::create_dir_all(out_abs.parent().unwrap()).unwrap();
    fs::write(&out_abs, b"glasses-output-bytes").unwrap();
    let mut hero = WorkItem::new_image("img-hero", "Hero");
    hero.output_path = "outputs/hero.png".to_owned();
    let out_rec = OutputRecord {
        id: "out-glasses-1".to_owned(),
        work_item_id: "img-glasses".to_owned(),
        work_item_name: "Glasses".to_owned(),
        path: out_rel.to_owned(),
        size_bytes: 20,
        work_item_snapshot: WorkItem::new_image("img-glasses", "Glasses"),
        ..OutputRecord::default()
    };
    handle.project.output_history.push(out_rec);

    let mut ch = WorkItem::new_character_dataset("char-1", "Mira");
    ch.tuning.character_dataset.concept_tags.push(
        crate::project::character_dataset::CharacterConceptTag {
            id: "tag-boots".to_owned(),
            label: "Red Boots".to_owned(),
            trigger_token: "mira_boots".to_owned(),
            visual_description: "tall red leather boots".to_owned(),
            caption_phrase: "wearing mira_boots".to_owned(),
            reference_input: Some(WorkInput::AssetFile {
                path: ref_rel.to_owned(),
                role: InputRole::Reference,
            }),
            ..Default::default()
        },
    );
    ch.tuning.character_dataset.concept_tags.push(
        crate::project::character_dataset::CharacterConceptTag {
            id: "tag-glasses".to_owned(),
            label: "Glasses".to_owned(),
            trigger_token: "mira_glasses".to_owned(),
            visual_description: "round gold eyeglasses".to_owned(),
            caption_phrase: "wearing mira_glasses".to_owned(),
            reference_input: Some(WorkInput::OutputRef {
                output_id: "out-glasses-1".to_owned(),
                role: InputRole::Reference,
            }),
            ..Default::default()
        },
    );
    handle.project.work_items = vec![hero, ch];

    let (linked_ids, linked_paths) = handle
        .project
        .collect_linked_output_refs(&BTreeMap::new(), &BTreeMap::new());
    assert!(linked_ids.contains("out-glasses-1"));
    assert!(linked_paths.contains(ref_rel));
    assert!(linked_paths.contains(out_rel));

    let changed = handle
        .project
        .preserve_reference_on_work_items(&root, Some(ref_rel), None);
    assert!(changed);
    let blob_path = match handle.project.work_items[1]
        .tuning
        .character_dataset
        .concept_tags[0]
        .reference_input
        .as_ref()
    {
        Some(WorkInput::AssetFile { path, .. }) => path.clone(),
        other => panic!("expected preserved AssetFile, got {other:?}"),
    };
    assert!(is_preserved_input_path(&blob_path));
    assert!(
        handle
            .project
            .collect_active_item_provenance_blobs()
            .contains(&blob_path)
    );

    let _ = fs::remove_dir_all(&root);
}

#[test]
fn character_concept_conflict_stripping_ref_slots_contrast_and_tailoring_prompts() {
    // 1. Expanded footwear conflict stripping covers oxfords, low-tops, runners, "with ...",
    //    un-comma'd "jeans and boots", and standalone footwear outfits.
    assert_eq!(
        strip_conflicting_footwear(
            "wearing a navy tailored blazer, white tee, tailored slate trousers, and leather oxfords"
        ),
        "wearing a navy tailored blazer, white tee, and tailored slate trousers"
    );
    assert_eq!(
        strip_conflicting_footwear(
            "wearing a forest-green knit sweater, relaxed indigo jeans, and canvas low-tops"
        ),
        "wearing a forest-green knit sweater, and relaxed indigo jeans"
    );
    assert_eq!(
        strip_conflicting_footwear(
            "wearing a slate windbreaker, charcoal cargo trousers, and grey trail runners"
        ),
        "wearing a slate windbreaker, and charcoal cargo trousers"
    );
    assert_eq!(
        strip_conflicting_footwear("wearing black jeans with worn leather combat boots"),
        "wearing black jeans"
    );
    assert_eq!(
        strip_conflicting_footwear("wearing a dark jacket, jeans and brown leather boots"),
        "wearing a dark jacket, and jeans"
    );
    assert_eq!(strip_conflicting_footwear("wearing leather boots"), "");

    // 2. Non-footwear categories (e.g. Outerwear, Neckwear) strip conflicting garments cleanly.
    assert_eq!(
        strip_conflicting_outfit_categories(
            "wearing an olive canvas field jacket over a white tee",
            &[ConceptCategory::Outerwear]
        ),
        "wearing a white tee"
    );
    assert_eq!(
        strip_conflicting_outfit_categories(
            "wearing a charcoal wool coat with upturned collar",
            &[ConceptCategory::Outerwear]
        ),
        ""
    );
    assert_eq!(
        strip_conflicting_outfit_categories(
            "wearing a camel wool overcoat and knit scarf",
            &[ConceptCategory::Outerwear]
        ),
        "wearing knit scarf"
    );
    assert_eq!(
        strip_conflicting_outfit_categories(
            "wearing a camel wool overcoat and a knit scarf",
            &[ConceptCategory::Outerwear]
        ),
        "wearing a knit scarf"
    );
    assert_eq!(
        strip_conflicting_outfit_categories(
            "wearing a white heavy cotton tee and subtle silver chain",
            &[ConceptCategory::Neckwear]
        ),
        "wearing a white heavy cotton tee"
    );

    // 3. Dedicated concept tag reference photos occupy slots AFTER character references so
    //    identity leads never mislabel a shoe photo as a character face, removable_traits
    //    don't contradict active tags, and double "wearing" is prevented.
    let mut proj = Project::new("Concept Ref Slots Test");
    let mut wi = WorkItem::new_character_dataset("char-slots", "Elena");
    wi.select_model(
        "Qwen/Qwen-Image-Edit-2511".to_owned(),
        Some(ModelAdapter::QwenImageEdit),
    );
    wi.inputs.push(WorkInput::AssetFile {
        path: "assets/hero.png".to_owned(),
        role: InputRole::Reference,
    });
    wi.tuning.character_dataset.trigger_word = "elena9k".to_owned();
    wi.tuning.character_dataset.class_token = "woman".to_owned();
    wi.tuning.character_dataset.removable_traits =
        "red sneakers, blue hoodie, white studio wall".to_owned();

    let tag_id = wi.tuning.character_dataset.add_concept_tag();
    {
        let tag = &mut wi.tuning.character_dataset.concept_tags[0];
        tag.trigger_token = "elena9k_shoes".to_owned();
        tag.visual_description = "wearing crimson leather high-top sneakers".to_owned();
        tag.caption_phrase = "wearing elena9k_shoes".to_owned();
        tag.scope = ConceptVisibilityScope::FullBody;
        tag.target_coverage = 0.75;
        tag.anchor_in_stage1 = true;
        tag.reference_input = Some(WorkInput::AssetFile {
            path: "assets/crimson_shoes.png".to_owned(),
            role: InputRole::Reference,
        });
    }
    wi.tuning.character_dataset.assign_concept_tags_to_shots();

    // Promote a Stage 1 full-body anchor (which carries the shoes tag).
    let s1_fb_rec = proj.record_output(
        "outputs/s1_fb.png".to_owned(),
        512,
        WorkItem::new_image("s1-fullbody", "Full-Body Anchor"),
        Vec::new(),
    );
    wi.tuning.character_dataset.record_candidate(
        "s1-fullbody",
        s1_fb_rec.id.clone(),
        s1_fb_rec.path.clone(),
        104,
    );
    assert!(
        wi.tuning
            .character_dataset
            .toggle_anchor_promotion("s1-fullbody", &s1_fb_rec.id)
    );

    let tagged_id = wi
        .tuning
        .character_dataset
        .shots
        .iter()
        .find(|s| s.stage == CharacterStage::Stage2Dataset && s.concept_tag_ids.contains(&tag_id))
        .unwrap()
        .id
        .clone();
    let contrast_id = wi
        .tuning
        .character_dataset
        .shots
        .iter()
        .find(|s| {
            s.stage == CharacterStage::Stage2Dataset
                && s.category == CharacterShotCategory::FullBody
                && !s.concept_tag_ids.contains(&tag_id)
        })
        .unwrap()
        .id
        .clone();

    // Turnaround 2x2 grid prompt includes Stage 1 anchored signature shoes.
    let grid_prompt = wi
        .tuning
        .character_dataset
        .compose_turnaround_grid_prompt(ModelAdapter::QwenImageEdit, "Qwen/Qwen-Image-Edit-2511");
    assert!(grid_prompt.contains("crimson leather high-top sneakers"));
    assert!(!grid_prompt.contains("wearing wearing"));

    proj.work_items.push(wi);

    // Enqueue tagged full-body shot on Qwen-Image-Edit (max 3 refs):
    // Slot 1 = Hero, Slot 2 = Promoted s1-fullbody anchor, Slot 3 = crimson_shoes.png!
    let tagged_q = proj
        .enqueue_character_shots_with_active(
            "char-slots",
            &CharacterRunMode::SingleShot {
                shot_id: tagged_id.clone(),
                reroll_seed: false,
            },
            &BTreeMap::new(),
        )
        .unwrap();
    let p_tagged = &tagged_q[0].item.prompt;
    assert_eq!(tagged_q[0].item.inputs.len(), 3);
    assert!(matches!(
        &tagged_q[0].item.inputs[2],
        WorkInput::AssetFile { path, .. } if path == "assets/crimson_shoes.png"
    ));
    assert!(
        p_tagged.contains("Picture 1 (cross-referenced with Picture 2)"),
        "character lead must only reference character slots 1..2, got: {p_tagged}"
    );
    assert!(
        !p_tagged.contains("cross-referenced with Picture 2, Picture 3"),
        "shoe photo in Picture 3 must not be cited as a character face reference"
    );
    assert!(
        p_tagged.contains(
            "Clearly wearing the exact same crimson leather high-top sneakers from Picture 3."
        ),
        "tag clause should cite Picture 3 without double 'wearing', got: {p_tagged}"
    );
    assert!(
        !p_tagged.contains("Replace the original reference's red sneakers"),
        "removable_traits must strip conflicting footwear when signature footwear tag is active: {p_tagged}"
    );
    assert!(p_tagged.contains("blue hoodie"));

    // Enqueue untagged contrast full-body shot: gets positive contrast cue WITHOUT naming crimson sneakers!
    let contrast_q = proj
        .enqueue_character_shots_with_active(
            "char-slots",
            &CharacterRunMode::SingleShot {
                shot_id: contrast_id.clone(),
                reroll_seed: false,
            },
            &BTreeMap::new(),
        )
        .unwrap();
    let p_contrast = &contrast_q[0].item.prompt;
    assert!(!p_contrast.contains("crimson leather"));
    assert!(p_contrast.contains("Wear different everyday footwear matching the current outfit"));

    // 4. LLM tailoring message builder & parser include `label` rewriting and signature tag rules.
    let ch_cfg = &proj.work_items[0].tuning.character_dataset;
    let s2_sample: Vec<CharacterShotSpec> = ch_cfg
        .shots
        .iter()
        .filter(|s| s.id == tagged_id || s.id == contrast_id)
        .cloned()
        .collect();
    let (sys_msg, user_msg) = crate::prompt_expand::build_tailor_character_shots_messages(
        "cyberpunk neon courier",
        CharacterDomainPreset::Cinematic,
        false,
        &ch_cfg.class_token,
        &ch_cfg.identity_summary,
        &ch_cfg.concept_tags,
        &s2_sample,
        &["Neon Rooftop Close-Up".to_owned()],
        0,
        1,
    );
    assert!(sys_msg.contains("Write `label`"));
    assert!(sys_msg.contains("elena9k_shoes"));
    assert!(sys_msg.contains("Anti-Conflict & Anti-Bleed Rules"));
    assert!(user_msg.contains("active_concept_tags"));
    assert!(user_msg.contains("contrast_for_concepts"));
    assert!(user_msg.contains("Neon Rooftop Close-Up"));

    let parsed = crate::prompt_expand::parse_tailored_shots_json(
        r#"{"shots":[{"id":"s2-05","label":"Neon Alley Stride","prompt_body":"Full-body walking shot down a glowing alley.","caption_template":"full-body neon alley stride","outfit_hint":"wearing a cropped techwear jacket and dark cargos"}]}"#,
    )
    .unwrap();
    assert_eq!(parsed.len(), 1);
    assert_eq!(parsed[0].label, "Neon Alley Stride");
    assert!(parsed[0].prompt_body.contains("{outfit}"));
    assert!(parsed[0].caption_template.contains("{trigger}"));
    assert!(parsed[0].caption_template.contains("{outfit}"));
}

#[test]
fn character_multiconcept_skeleton_frontloaded_captions_and_secondary_triggers() {
    use crate::hardware::{HardwareProfile, evaluate_queue_compatibility};
    use crate::hf::cache::read_safetensors_lora_summary;
    use crate::project::character_presets::{
        describe_tailored_stage2_plan, plan_tailored_stage2_skeleton,
    };
    use crate::project::{
        CharacterConceptTag, CharacterDatasetConfig, CharacterDomainPreset, CharacterShotCategory,
        CharacterShotSpec, CharacterStage, ConceptVisibilityScope, LoraConfig, LoraTrainConfig,
        ModelAdapter, SystemConfig, WorkItem,
    };
    use crate::queue::PlannedStep;

    // 1. Disjoint rare token pool + main-trigger overlap detection + standalone product caption.
    let mut cfg = CharacterDatasetConfig {
        character_name: "Elena".to_owned(),
        trigger_word: "elena9k".to_owned(),
        class_token: "woman".to_owned(),
        ..Default::default()
    };
    let t1_id = cfg.add_concept_tag();
    let t1 = cfg.concept_tags.iter_mut().find(|t| t.id == t1_id).unwrap();
    assert!(!t1.overlaps_main_trigger(&cfg.trigger_word));
    assert!(t1.include_ref_in_lora);
    t1.label = "Crimson Sneakers".to_owned();
    t1.visual_description = "crimson leather high-top sneakers with white soles".to_owned();
    t1.scope = ConceptVisibilityScope::FullBody;
    t1.caption_phrase = format!("wearing {}", t1.trigger_token);
    let t1_tok = t1.trigger_token.clone();

    // Standalone product caption contains the secondary trigger, NOT the main character trigger.
    let standalone = t1.standalone_product_caption(CharacterDomainPreset::Photorealistic);
    assert!(standalone.contains(&t1_tok));
    assert!(!standalone.contains("elena9k"));

    // Overlap detector flags shared prefix tokens like `elena9k_shoes`.
    let overlapping = CharacterConceptTag {
        trigger_token: "elena9k_shoes".to_owned(),
        ..Default::default()
    };
    assert!(overlapping.overlaps_main_trigger("elena9k"));
    assert!(!overlapping.overlaps_main_trigger("other9k"));

    // 2. From-scratch tailored skeleton boosts FullBody + adds AccessoryDetail slots for concept tags.
    let skeleton = plan_tailored_stage2_skeleton(20, &cfg.concept_tags);
    assert_eq!(skeleton.len(), 20);
    assert!(
        skeleton.iter().all(|s| s.prompt_body.is_empty()),
        "from-scratch tailored skeleton should leave prompt_body empty for the LLM to author"
    );
    let detail_count = skeleton
        .iter()
        .filter(|s| s.category == CharacterShotCategory::AccessoryDetail)
        .count();
    let fullbody_count = skeleton
        .iter()
        .filter(|s| s.category == CharacterShotCategory::FullBody)
        .count();
    assert!(
        detail_count >= 2,
        "expected dedicated AccessoryDetail shots, got {detail_count}"
    );
    assert!(
        fullbody_count >= 6,
        "expected boosted FullBody coverage for footwear concept, got {fullbody_count}"
    );
    let plan_desc = describe_tailored_stage2_plan(20, &cfg.concept_tags);
    assert!(plan_desc.contains("Detail"));
    assert!(plan_desc.contains("Full-Body"));

    // 3. Front-loaded concept caption placement in build_anti_bleed_caption.
    let mut detail_shot = skeleton
        .iter()
        .find(|s| s.category == CharacterShotCategory::AccessoryDetail)
        .unwrap()
        .clone();
    detail_shot.caption_template =
        "{trigger}, low-angle ground-level detail shot, {outfit}, rain-slicked cobblestone street"
            .to_owned();
    let caption = cfg.build_anti_bleed_caption(&detail_shot);
    let trig_pos = caption.find("elena9k woman").unwrap();
    let concept_pos = caption.find(&format!("wearing {t1_tok}")).unwrap();
    let env_pos = caption.find("rain-slicked cobblestone street").unwrap();
    assert!(
        trig_pos < concept_pos && concept_pos < env_pos,
        "concept phrase should be front-loaded before environment details: {caption}"
    );

    // 4. AccessoryDetail shots are NOT auto-rejected by Best-of-K when face detection returns None.
    cfg.shots.push(CharacterShotSpec {
        id: "s2-detail-test".to_owned(),
        label: "Footwear Detail".to_owned(),
        stage: CharacterStage::Stage2Dataset,
        category: CharacterShotCategory::AccessoryDetail,
        ..detail_shot.clone()
    });
    cfg.record_candidate(
        "s2-detail-test",
        "out-detail-1".to_owned(),
        "outputs/detail_1.png".to_owned(),
        701,
    );
    cfg.candidates
        .get_mut("s2-detail-test")
        .unwrap()
        .first_mut()
        .unwrap()
        .face_detected = false;
    cfg.apply_best_of_k_selection();
    let det_cand = &cfg.candidates["s2-detail-test"][0];
    assert!(
        det_cand.selected,
        "AccessoryDetail shot with no visible face must not be auto-rejected"
    );

    // 5. Secondary triggers in ModelTuning + prompt expansion preservation.
    let mut img_wi = WorkItem::new_image("img-sec", "Secondary Trigger Test");
    img_wi.prompt = format!("full-body street portrait of elena9k woman wearing {t1_tok}");
    img_wi.tuning.loras.push(LoraConfig {
        repo_id: "outputs/elena.safetensors".to_owned(),
        weight_name: None,
        scale: 0.9,
        target: None,
        trigger_word: Some("elena9k woman".to_owned()),
        auto_apply_trigger: true,
        secondary_triggers: vec![t1_tok.clone(), "vxk7r".to_owned()],
        active_secondary_triggers: Vec::new(), // chips OFF by default
    });
    // Active triggers only includes primary when chips are OFF:
    assert_eq!(img_wi.tuning.active_lora_triggers(), vec!["elena9k woman"]);
    // Preserved triggers for prompt expansion includes `t1_tok` because user typed it, but not `vxk7r`:
    let preserved = img_wi
        .tuning
        .preserved_lora_triggers_for_prompt(&img_wi.prompt);
    assert!(preserved.contains(&"elena9k woman".to_owned()));
    assert!(preserved.contains(&t1_tok));
    assert!(!preserved.contains(&"vxk7r".to_owned()));
    // Turning the chip ON adds it to active_lora_triggers:
    img_wi.tuning.loras[0]
        .active_secondary_triggers
        .push(t1_tok.clone());
    assert_eq!(
        img_wi.tuning.active_lora_triggers(),
        vec!["elena9k woman".to_owned(), t1_tok.clone()]
    );

    // 6. Crop guardrail warning when !aspect_bucketing && face_aware_crop && !secondary_triggers.is_empty().
    let mut lora_wi = WorkItem::new_lora_train("lora-crop", "Crop Guardrail");
    lora_wi.tuning.lora_train = LoraTrainConfig {
        aspect_bucketing: false,
        face_aware_crop: true,
        secondary_triggers: vec![t1_tok.clone()],
        ..Default::default()
    };
    let step = PlannedStep {
        item: lora_wi,
        resolved_inputs: Vec::new(),
        audio_resolved_inputs: Vec::new(),
        skip_unchanged_output: None,
        skip_unchanged_backup: None,
        variation_of: None,
        source_work_item_id: None,
        character_shot_id: None,
    };
    let warnings = evaluate_queue_compatibility(
        &HardwareProfile::default(),
        &SystemConfig::default(),
        &[step],
    );
    assert!(
        warnings
            .iter()
            .any(|w| w.title.contains("Face-aware crop")
                || w.suggestion.contains("Aspect Bucketing")),
        "expected face-aware crop warning with secondary triggers, got: {warnings:?}"
    );

    // 7. Safetensors metadata reader parses `ligma.secondary_triggers`.
    let tmp = unique_temp_dir("st-sec-triggers");
    let st_path = tmp.join("elena.safetensors");
    let header_json = serde_json::json!({
        "__metadata__": {
            "base_model": "black-forest-labs/FLUX.2-klein-base-9B",
            "modelspec.architecture": "flux2-klein-9b",
            "trigger_word": "elena9k woman",
            "ligma.secondary_triggers": serde_json::to_string(&vec![t1_tok.clone(), "vxk7r".to_owned()]).unwrap(),
            "ligma.rank": "32",
            "ligma.alpha": "32"
        },
        "transformer.dummy": { "dtype": "F16", "shape": [1], "data_offsets": [0, 2] }
    });
    let header_bytes = serde_json::to_vec(&header_json).unwrap();
    let mut raw = Vec::new();
    raw.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    raw.extend_from_slice(&header_bytes);
    raw.extend_from_slice(&[0u8, 0u8]);
    fs::write(&st_path, raw).unwrap();
    let summary = read_safetensors_lora_summary(&st_path).unwrap();
    assert_eq!(summary.trigger_word.as_deref(), Some("elena9k woman"));
    assert_eq!(summary.secondary_triggers, vec![t1_tok, "vxk7r".to_owned()]);
    assert_eq!(summary.target_adapter, Some(ModelAdapter::Flux2KleinKv));
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn advanced_json_overrides_survive_sanitize_and_queue_without_slider_clamping() {
    use crate::project::character_presets::plan_tailored_stage2_skeleton;
    use crate::project::{
        CharacterConceptTag, CharacterPackSize, CharacterRunMode, CharacterStage, InputRole,
        ModelAdapter, Project, WorkInput, WorkItem,
    };

    // 1. Character Studio Advanced JSON overrides (K=10, min_identity_score=0.05, ip_adapter_scale=1.6,
    //    2048px shot dims, target_coverage=0.0 manual-only, custom_shot_count=80 / 4).
    let mut proj = Project::new("Override Preservation");
    let mut ch = WorkItem::new_character_dataset("char-ov", "Elena Override");
    ch.select_model(
        "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
        Some(ModelAdapter::Flux2KleinKv),
    );
    ch.inputs.push(WorkInput::AssetFile {
        path: "assets/hero.png".to_owned(),
        role: InputRole::Reference,
    });
    {
        let cfg = &mut ch.tuning.character_dataset;
        cfg.candidates_per_shot = 10;
        cfg.min_identity_score = 0.05;
        cfg.ip_adapter_scale = 1.6;
        cfg.pack_size = CharacterPackSize::Custom;
        cfg.custom_shot_count = 80;
        cfg.concept_tags.push(CharacterConceptTag {
            id: "tag-manual".to_owned(),
            label: "Manual Ring".to_owned(),
            trigger_token: "zqv9k".to_owned(),
            target_coverage: 0.0,
            ..Default::default()
        });
        if let Some(s2) = cfg
            .shots
            .iter_mut()
            .find(|s| s.stage == CharacterStage::Stage2Dataset)
        {
            s2.width = 2048;
            s2.height = 2048;
        }
        // Keep only 1 Stage 2 shot enabled so we can assert exact K=10 queue expansion.
        let mut kept_one = false;
        for s in &mut cfg.shots {
            if s.stage == CharacterStage::Stage2Dataset {
                if !kept_one {
                    s.enabled = true;
                    kept_one = true;
                } else {
                    s.enabled = false;
                }
            }
        }
        cfg.sanitize();
        assert_eq!(cfg.candidates_per_shot, 10);
        assert!((cfg.min_identity_score - 0.05).abs() < 1e-6);
        assert!((cfg.ip_adapter_scale - 1.6).abs() < 1e-6);
        assert_eq!(cfg.custom_shot_count, 80);
        assert_eq!(cfg.concept_tags[0].target_coverage, 0.0);
        let first_s2 = cfg
            .shots
            .iter()
            .find(|s| s.stage == CharacterStage::Stage2Dataset)
            .unwrap();
        assert_eq!(first_s2.width, 2048);
        assert_eq!(first_s2.height, 2048);

        // target_coverage == 0.0 assigns 0 Stage 2 shots (manual-only) without panicking.
        cfg.assign_concept_tags_to_shots();
        assert!(
            cfg.shots
                .iter()
                .filter(|s| s.stage == CharacterStage::Stage2Dataset)
                .all(|s| !s.concept_tag_ids.contains(&"tag-manual".to_owned()))
        );

        // Both small (4) and large (80) custom shot counts work cleanly in tailored skeleton planner.
        let tiny_skel = plan_tailored_stage2_skeleton(4, &cfg.concept_tags);
        assert_eq!(tiny_skel.len(), 4);
        let big_skel = plan_tailored_stage2_skeleton(80, &cfg.concept_tags);
        assert_eq!(big_skel.len(), 80);
    }
    proj.work_items.push(ch);

    // Enqueue Stage 2 -> must generate all K=10 candidates, NOT clamp back to 4!
    let queued = proj
        .enqueue_character_shots_with_active(
            "char-ov",
            &CharacterRunMode::Stage2Dataset,
            &BTreeMap::new(),
        )
        .unwrap();
    assert_eq!(queued.len(), 10);

    // 2. LoRA Train Advanced JSON overrides survive sanitize().
    let mut lora = WorkItem::new_lora_train("lora-ov", "LoRA Override");
    lora.tuning.lora_train.resolution = 2048;
    lora.tuning.lora_train.rank = 256;
    lora.tuning.lora_train.alpha = 512;
    lora.tuning.lora_train.batch_size = 16;
    lora.tuning.lora_train.gradient_accumulation_steps = 32;
    lora.tuning.lora_train.caption_dropout = 0.8;
    lora.tuning.lora_train.sample_steps = 100;
    lora.tuning.lora_train.sanitize();
    assert_eq!(lora.tuning.lora_train.resolution, 2048);
    assert_eq!(lora.tuning.lora_train.rank, 256);
    assert_eq!(lora.tuning.lora_train.alpha, 512);
    assert_eq!(lora.tuning.lora_train.batch_size, 16);
    assert_eq!(lora.tuning.lora_train.gradient_accumulation_steps, 32);
    assert!((lora.tuning.lora_train.caption_dropout - 0.8).abs() < 1e-6);
    assert_eq!(lora.tuning.lora_train.sample_steps, 100);

    // 3. Image `num_images_per_prompt > 16` survives SimpleTuningEdits roundtrip.
    let mut img = WorkItem::new_image("img-ov", "Batch Override");
    img.select_model(
        "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
        Some(ModelAdapter::Flux2KleinKv),
    );
    img.tuning.num_images_per_prompt = 24;
    let mut edits = crate::SimpleTuningEdits::from_item(&img);
    edits.apply_to(&mut img).unwrap();
    assert_eq!(img.tuning.num_images_per_prompt, 24);
}
