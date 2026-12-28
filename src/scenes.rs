//! Headless snapshot scenes for `--snap <path> --scene <name>` and README media generation.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::config::RememberedServer;
use crate::deps::{self, DependencyReport};
use crate::hardware::{
    self, HardwareProfile, PreflightWarning, SystemUsageSnapshot, WarningSeverity,
};
use crate::hf::auth::{HfAuthState, TokenSource};
use crate::hf::cache::{CachedGgufVariant, CachedModel, ModelCategory};
use crate::hf::hub::{DownloadState, HubModelResult};
use crate::hf::suggested::SuggestedTierFilter;
use crate::hf::variants::{RepoFileEntry, build_repo_manifest};
use crate::network::{self, JobPhase, LanSetupReport, QueuedJobSummary, ServerInfo};
use crate::project::{InputRole, OffloadMode, Project, ProjectHandle, WorkInput, WorkItem};
use crate::queue::WorkItemRunState;
use crate::workspace::{ExecutionReport, PreviewContent, ProjectFilesSnapshot, TreeSelection};
use crate::{MenuTab, PreflightPromptState, PreflightRunTarget, RemoteServerState, State};

pub(crate) type SceneEntry = (&'static str, fn(&mut State));

const DEMO_CAT_PROMPT: &str = "A cozy orange tabby cat curled up peacefully asleep on a soft woven rug in front of a crackling stone fireplace, warm golden firelight reflecting on its fur, shallow depth of field, photorealistic, high detail";

fn demo_cat_preview(s: &mut State, rel_path: &str) {
    let path = PathBuf::from("docs/media/demo-orange-cat.jpg");
    if !path.is_file() {
        return;
    }
    let bytes_len = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    let cache = s
        .image_cache
        .get_or_insert_with(|| rune::ImageCache::new(Arc::new(|| {})));
    let img = cache.file_scaled(&path, 960.0, 2.0);
    let _ = img.wait();
    s.preview = PreviewContent::Image {
        rel_path: rel_path.to_owned(),
        image: img,
        bytes_len,
    };
}

fn demo_usage(
    cpu_pct: f32,
    ram_used_mb: u64,
    ram_total_mb: u64,
    gpu: Option<(f32, u64, u64)>,
) -> SystemUsageSnapshot {
    SystemUsageSnapshot {
        sampled: true,
        cpu_pct,
        ram_used_mb,
        ram_total_mb,
        gpu_util_pct: gpu.map(|g| g.0),
        vram_used_mb: gpu.map(|g| g.1),
        vram_total_mb: gpu.map(|g| g.2),
    }
}

fn demo_orange_cat_project() -> Project {
    let mut proj = Project::new("Orange Cat by the Fireplace");
    let mut img = WorkItem::new_image("img-001", "Sleeping Orange Cat");
    img.prompt = DEMO_CAT_PROMPT.to_owned();
    img.expand_prompt = true;
    img.expanded_prompt = Some(
        "Intimate editorial photograph of a ginger tabby cat fast asleep on a hand-woven cream and terracotta wool rug beside a rustic stone hearth, embers glowing softly behind dark iron grating, warm golden firelight highlighting soft whiskers and striped fur, 50mm lens f/2.0 shallow depth of field.".to_owned(),
    );
    img.output_path = "outputs/orange-cat.png".to_owned();
    let mut vid = WorkItem::new_video("vid-001", "Warm Firelight Clip");
    vid.prompt = "Gentle breathing motion of the sleeping orange tabby cat as fireplace embers flicker softly in the background. Locked-off static camera, warm natural lighting.".to_owned();
    vid.inputs.push(WorkInput::WorkItemOutput {
        work_item_id: "img-001".to_owned(),
        role: InputRole::FirstFrame,
    });
    vid.output_path = "outputs/warm-firelight-clip.mp4".to_owned();
    proj.work_items = vec![img, vid];
    proj.system.local_llm.enabled = true;
    proj.system.local_llm.model_id = "Qwen/Qwen3-8B-GGUF".to_owned();
    proj
}

pub(crate) const SCENES: &[SceneEntry] = &[
    ("default", |_| {}),
    ("settings", |s| {
        s.active_menu = Some(MenuTab::Settings);
    }),
    ("workspace", |s| {
        let mut proj = Project::new("Winter Poster");
        let mut kf0 = WorkItem::new_image("img-001", "Headshot 1");
        kf0.inputs.push(WorkInput::AssetFile {
            path: "assets/base_portrait.png".to_owned(),
            role: InputRole::Reference,
        });
        let mut comp = WorkItem::new_image("img-002", "Composite 1");
        comp.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-001".to_owned(),
            role: InputRole::Reference,
        });
        let mut vid = WorkItem::new_video("vid-001", "FLF2V Bridge 1");
        vid.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-001".to_owned(),
            role: InputRole::FirstFrame,
        });
        vid.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-002".to_owned(),
            role: InputRole::LastFrame,
        });
        proj.work_items = vec![kf0, comp, vid];
        s.expanded_items.insert("img-001".to_owned());
        s.work_item_states
            .insert("img-001".to_owned(), WorkItemRunState::Completed);
        s.work_item_states.insert(
            "img-002".to_owned(),
            WorkItemRunState::Running {
                step: 4,
                total: 8,
                message: "FLUX.2-klein step 4/8".to_owned(),
            },
        );
        s.project_files = ProjectFilesSnapshot {
            prompts: vec!["prompts/look_layer.txt".to_owned()],
            assets: vec!["assets/base_portrait.png".to_owned()],
            outputs: vec!["outputs/img-001.png".to_owned()],
            ..ProjectFilesSnapshot::default()
        };
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/workspace/winter-poster"),
            project: proj,
        });
        s.select_tree_node(TreeSelection::WorkItemPrompt("img-001".to_owned()));
        s.preview = PreviewContent::Video {
            rel_path: "outputs/vid-001.mp4".to_owned(),
            bytes_len: 14_500_000,
        };
        s.status_text = "FLUX.2-klein step 4/8".to_owned();
    }),
    ("projects", |s| {
        let p1 = PathBuf::from("/workspace/winter-poster");
        let p2 = PathBuf::from("/workspace/studio-portraits");
        s.config.link_project("Studio Portraits".to_owned(), p2);
        s.config
            .link_project("Winter Poster".to_owned(), p1.clone());
        s.active_project = Some(ProjectHandle {
            root: p1,
            project: Project::new("Winter Poster"),
        });
        s.active_menu = Some(MenuTab::Projects);
        s.status_text = "Opened project: Winter Poster".to_owned();
    }),
    ("new-project", |s| {
        s.active_menu = Some(MenuTab::Projects);
        s.new_project_modal_open = true;
        s.project_new_name.text = "Winter Poster".to_owned();
        s.project_new_dir.text = "/home/user/Projects".to_owned();
    }),
    ("hf", |s| {
        let proj = demo_orange_cat_project();
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        s.expanded_items.insert("img-001".to_owned());
        s.select_tree_node(TreeSelection::WorkItemPrompt("img-001".to_owned()));
        demo_cat_preview(s, "outputs/orange-cat.png");
        s.system_usage = demo_usage(16.0, 15_360, 65_536, Some((18.0, 4_096, 12_288)));
        s.active_menu = Some(MenuTab::HuggingFace);
        s.drawer_width = 440.0;
        s.hf_auth = HfAuthState::SignedIn {
            username: "studio-user".to_owned(),
            source: TokenSource::CachedFile,
        };
        s.hf_cache_loaded = true;
        s.hf_cached_models = vec![
            CachedModel {
                repo_id: "Qwen/Qwen3-8B-GGUF".to_owned(),
                category: ModelCategory::LocalInference,
                size_bytes: 5_030_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/qwen3-8b"),
                gguf_files: vec!["Qwen3-8B-Q4_K_M.gguf".to_owned()],
                gguf_variants: vec![CachedGgufVariant {
                    label: "Q4_K_M".to_owned(),
                    primary_file: "Qwen3-8B-Q4_K_M.gguf".to_owned(),
                    files: vec!["Qwen3-8B-Q4_K_M.gguf".to_owned()],
                    size_bytes: 5_030_000_000,
                    incomplete: false,
                }],
                mmproj_files: Vec::new(),
                cached_weight_files: vec!["Qwen3-8B-Q4_K_M.gguf".to_owned()],
                supported: true,
                detected_adapter: None,
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "black-forest-labs/flux-3-image-klein".to_owned(),
                category: ModelCategory::ImageGeneration,
                size_bytes: 21_797_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux3-klein"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Flux3Klein),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "mflux-community/flux2-klein-9b-mflux-q8".to_owned(),
                category: ModelCategory::ImageGeneration,
                size_bytes: 17_400_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux2-klein-9b-mlx-q8"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
                category: ModelCategory::ImageGeneration,
                size_bytes: 34_725_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux2"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned(),
                category: ModelCategory::VideoGeneration,
                size_bytes: 34_200_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/wan22"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Wan22),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "MiniMaxAI/MiniMax-H3".to_owned(),
                category: ModelCategory::VideoGeneration,
                size_bytes: 61_700_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/minimax-h3"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::MiniMaxH3),
                supported_categories: vec![
                    ModelCategory::VideoGeneration,
                    ModelCategory::AudioGeneration,
                ],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "cvssp/audioldm2-large".to_owned(),
                category: ModelCategory::AudioGeneration,
                size_bytes: 2_950_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/audioldm2"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::AudioLdm2),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "studio/flux2-klein-watercolor-lora".to_owned(),
                category: ModelCategory::Lora,
                size_bytes: 242_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/klein-watercolor-lora"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: vec!["watercolor_v1.safetensors".to_owned()],
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
                supported_categories: vec![ModelCategory::Lora],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: Some(crate::hf::cache::LoraMetadata {
                    base_models: vec!["black-forest-labs/FLUX.2-klein-9B".to_owned()],
                    target_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
                    target_variant: Some("klein-9b".to_owned()),
                    target_label: "FLUX.2-klein 9B".to_owned(),
                    trigger_words: vec!["watercolor ink".to_owned()],
                    weight_files: vec![crate::hf::cache::CachedFileEntry {
                        path: "watercolor_v1.safetensors".to_owned(),
                        size_bytes: 242_000_000,
                    }],
                }),
            },
        ];
        let gib: u64 = 1024 * 1024 * 1024;
        let qwen_demo_repo = "Qwen/Qwen3-30B-A3B-GGUF";
        let qwen_manifest = build_repo_manifest(
            qwen_demo_repo,
            &[
                RepoFileEntry {
                    path: "config.json".to_owned(),
                    size_bytes: 1_536,
                },
                RepoFileEntry {
                    path: "mmproj-BF16.gguf".to_owned(),
                    size_bytes: 1_180_000_000,
                },
                RepoFileEntry {
                    path: "Qwen3-30B-A3B-IQ2_XS.gguf".to_owned(),
                    size_bytes: 9 * gib,
                },
                RepoFileEntry {
                    path: "Qwen3-30B-A3B-IQ3_XXS.gguf".to_owned(),
                    size_bytes: 13 * gib,
                },
                RepoFileEntry {
                    path: "Qwen3-30B-A3B-UD-Q4_K_M-00001-of-00002.gguf".to_owned(),
                    size_bytes: 10 * gib,
                },
                RepoFileEntry {
                    path: "Qwen3-30B-A3B-UD-Q4_K_M-00002-of-00002.gguf".to_owned(),
                    size_bytes: 8 * gib,
                },
                RepoFileEntry {
                    path: "Qwen3-30B-A3B-Q5_K_M.gguf".to_owned(),
                    size_bytes: 22 * gib,
                },
                RepoFileEntry {
                    path: "Qwen3-30B-A3B-Q6_K.gguf".to_owned(),
                    size_bytes: 25 * gib,
                },
                RepoFileEntry {
                    path: "Qwen3-30B-A3B-Q8_0.gguf".to_owned(),
                    size_bytes: 33 * gib,
                },
                RepoFileEntry {
                    path: "Qwen3-30B-A3B-BF16-00001-of-00002.gguf".to_owned(),
                    size_bytes: 32 * gib,
                },
                RepoFileEntry {
                    path: "Qwen3-30B-A3B-BF16-00002-of-00002.gguf".to_owned(),
                    size_bytes: 30 * gib,
                },
            ],
        );
        s.hf_manifests.insert(
            qwen_demo_repo.to_owned(),
            crate::RepoManifestState::Ready(qwen_manifest),
        );
        s.hf_expanded_repo = Some(qwen_demo_repo.to_owned());
        s.hf_search_input.text = "qwen3 gguf".to_owned();
        s.hf_search_results = vec![
            HubModelResult {
                repo_id: qwen_demo_repo.to_owned(),
                pipeline_tag: Some("text-generation".to_owned()),
                category: ModelCategory::LocalInference,
                downloads: 92_400,
                likes: 2_310,
                gated: false,
                supported: true,
                supported_categories: vec![ModelCategory::LocalInference],
                lora: None,
            },
            HubModelResult {
                repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
                pipeline_tag: Some("text-to-image".to_owned()),
                category: ModelCategory::ImageGeneration,
                downloads: 68_000,
                likes: 1_400,
                gated: false,
                supported: true,
                supported_categories: vec![ModelCategory::ImageGeneration],
                lora: None,
            },
        ];
        s.hardware =
            crate::hardware::parse_nvidia_smi_csv("NVIDIA GeForce RTX 3080 Ti, 12288, 8.6", 65_536);
        s.status_text = "Inspected Qwen/Qwen3-30B-A3B-GGUF: 7 variants, 183.1 GB total".to_owned();
    }),
    ("hf-suggested", |s| {
        let proj = demo_orange_cat_project();
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        s.expanded_items.insert("img-001".to_owned());
        s.select_tree_node(TreeSelection::WorkItemPrompt("img-001".to_owned()));
        demo_cat_preview(s, "outputs/orange-cat.png");
        s.system_usage = demo_usage(14.0, 14_336, 65_536, Some((12.0, 2_048, 12_288)));
        s.active_menu = Some(MenuTab::HuggingFace);
        s.drawer_width = 440.0;
        s.hardware =
            crate::hardware::parse_nvidia_smi_csv("NVIDIA GeForce RTX 3080 Ti, 12288, 8.6", 65_536);
        s.hf_suggested_filter = SuggestedTierFilter::Auto;
        s.status_text = "Suggested open-weight models for Mid VRAM (10–16 GB)".to_owned();
    }),
    ("hf-scanning", |s| {
        s.active_menu = Some(MenuTab::HuggingFace);
        s.hf_cache_scanning = true;
        s.drawer_width = 440.0;
        s.hf_cached_models = vec![CachedModel {
            repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
            category: ModelCategory::ImageGeneration,
            size_bytes: 34_725_000_000,
            snapshot_count: 1,
            path: PathBuf::from("/cache/flux2"),
            gguf_files: Vec::new(),
            gguf_variants: Vec::new(),
            mmproj_files: Vec::new(),
            cached_weight_files: Vec::new(),
            supported: true,
            detected_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
            supported_categories: Vec::new(),
            incomplete: false,
            incomplete_bytes: 0,
            incomplete_blob_count: 0,
            pending_download_selection: None,
            lora: None,
        }];
        s.hf_download = DownloadState::Downloading {
            repo_id: "Qwen/Qwen3-30B-A3B-GGUF".to_owned(),
            variant_label: Some("UD-Q4_K_M".to_owned()),
            detail: "Downloading Qwen3-30B-A3B-GGUF · UD-Q4_K_M (11.2 / 18.0 GB, 62%)".to_owned(),
            progress: Some(0.62),
            cancel: Arc::new(AtomicBool::new(false)),
        };
        s.status_text = "Downloading Qwen3-30B-A3B-GGUF · UD-Q4_K_M (62%)".to_owned();
    }),
    ("hf-loras", |s| {
        let mut proj = demo_orange_cat_project();
        if let Some(img) = proj.work_items.first_mut() {
            img.tuning.loras = vec![crate::project::LoraConfig {
                repo_id: "studio/flux2-klein-watercolor-lora".to_owned(),
                weight_name: Some("watercolor_v1.safetensors".to_owned()),
                scale: 0.8,
                target: None,
                trigger_word: Some("watercolor ink".to_owned()),
                auto_apply_trigger: true,
            }];
        }
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        s.expanded_items.insert("img-001".to_owned());
        s.select_tree_node(TreeSelection::WorkItemConfig("img-001".to_owned()));
        demo_cat_preview(s, "outputs/orange-cat.png");
        s.system_usage = demo_usage(14.0, 14_336, 65_536, Some((16.0, 3_072, 12_288)));
        s.active_menu = Some(MenuTab::HuggingFace);
        s.hf_loras_tab = true;
        s.drawer_width = 440.0;
        s.hf_auth = HfAuthState::SignedIn {
            username: "studio-user".to_owned(),
            source: TokenSource::OAuth,
        };
        s.hf_cache_loaded = true;
        let klein_lora = crate::hf::cache::LoraMetadata {
            base_models: vec!["black-forest-labs/FLUX.2-klein-9B".to_owned()],
            target_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
            target_variant: Some("klein-9b".to_owned()),
            target_label: "FLUX.2-klein 9B".to_owned(),
            trigger_words: vec!["watercolor ink".to_owned()],
            weight_files: vec![crate::hf::cache::CachedFileEntry {
                path: "watercolor_v1.safetensors".to_owned(),
                size_bytes: 242_000_000,
            }],
        };
        let af_lora = crate::hf::cache::LoraMetadata {
            base_models: vec!["fal/AuraFlow-v0.3".to_owned()],
            target_adapter: None,
            target_variant: None,
            target_label: "AuraFlow-v0.3".to_owned(),
            trigger_words: Vec::new(),
            weight_files: vec![crate::hf::cache::CachedFileEntry {
                path: "sketch.safetensors".to_owned(),
                size_bytes: 185_000_000,
            }],
        };
        s.hf_cached_models = vec![
            CachedModel {
                repo_id: "black-forest-labs/flux-3-image-klein".to_owned(),
                category: ModelCategory::ImageGeneration,
                size_bytes: 21_797_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux3-klein"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Flux3Klein),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "mflux-community/flux2-klein-9b-mflux-q8".to_owned(),
                category: ModelCategory::ImageGeneration,
                size_bytes: 17_400_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux2-klein-9b-mlx-q8"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
                category: ModelCategory::ImageGeneration,
                size_bytes: 34_725_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux2"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
                supported_categories: vec![ModelCategory::ImageGeneration],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "studio/flux2-klein-watercolor-lora".to_owned(),
                category: ModelCategory::Lora,
                size_bytes: 242_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/klein-watercolor-lora"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: vec!["watercolor_v1.safetensors".to_owned()],
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
                supported_categories: vec![ModelCategory::Lora],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: Some(klein_lora.clone()),
            },
            CachedModel {
                repo_id: "community/auraflow-sketch-lora".to_owned(),
                category: ModelCategory::Lora,
                size_bytes: 185_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/af-lora"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: vec!["sketch.safetensors".to_owned()],
                supported: false,
                detected_adapter: None,
                supported_categories: vec![ModelCategory::Lora],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: Some(af_lora.clone()),
            },
        ];
        s.hf_lora_search_input.text = "FLUX.2-klein-9B".to_owned();
        s.hf_lora_search_supported_only = false;
        s.hf_lora_search_results = vec![
            HubModelResult {
                repo_id: "studio/flux2-klein-watercolor-lora".to_owned(),
                pipeline_tag: Some("text-to-image".to_owned()),
                category: ModelCategory::Lora,
                downloads: 4_800,
                likes: 210,
                gated: false,
                supported: true,
                supported_categories: vec![ModelCategory::Lora],
                lora: Some(klein_lora),
            },
            HubModelResult {
                repo_id: "community/auraflow-sketch-lora".to_owned(),
                pipeline_tag: Some("text-to-image".to_owned()),
                category: ModelCategory::Lora,
                downloads: 950,
                likes: 42,
                gated: false,
                supported: false,
                supported_categories: vec![ModelCategory::Lora],
                lora: Some(af_lora),
            },
        ];
        s.status_text = "HF LoRA search 'FLUX.2-klein-9B': 2 LoRA(s)".to_owned();
    }),
    ("light", |s| {
        s.config.dark_mode = false;
        s.config.server.server_name = "gpu-workstation".to_owned();
        s.sync_settings_edits();
        let proj = demo_orange_cat_project();
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        s.expanded_items.insert("img-001".to_owned());
        s.select_tree_node(TreeSelection::WorkItemPrompt("img-001".to_owned()));
        demo_cat_preview(s, "outputs/orange-cat.png");
        s.system_usage = demo_usage(19.0, 14_336, 65_536, Some((28.0, 6_144, 12_288)));
        s.active_menu = Some(MenuTab::Settings);
        s.status_text = "Light theme enabled".to_owned();
    }),
    ("tuning", |s| {
        let mut proj = demo_orange_cat_project();
        proj.enqueue_work_item("img-001");
        if let Some(img) = proj.work_items.first_mut() {
            img.tuning.seed = 108;
        }
        proj.enqueue_work_item("vid-001");
        s.hf_cached_models = vec![
            CachedModel {
                repo_id: "Qwen/Qwen3-8B-GGUF".to_owned(),
                category: ModelCategory::LocalInference,
                size_bytes: 5_030_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/qwen3-8b"),
                gguf_files: vec!["Qwen3-8B-Q4_K_M.gguf".to_owned()],
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: None,
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "black-forest-labs/flux-3-image-klein".to_owned(),
                category: ModelCategory::ImageGeneration,
                size_bytes: 21_797_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux3-klein"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Flux3Klein),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "mflux-community/flux2-klein-9b-mflux-q8".to_owned(),
                category: ModelCategory::ImageGeneration,
                size_bytes: 17_400_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux2-klein-9b-mlx-q8"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
                category: ModelCategory::ImageGeneration,
                size_bytes: 34_725_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux2"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned(),
                category: ModelCategory::VideoGeneration,
                size_bytes: 34_200_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/wan22"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Wan22),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "cvssp/audioldm2-large".to_owned(),
                category: ModelCategory::AudioGeneration,
                size_bytes: 2_950_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/audioldm2"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::AudioLdm2),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "studio/flux2-klein-watercolor-lora".to_owned(),
                category: ModelCategory::Lora,
                size_bytes: 242_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/klein-watercolor-lora"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: vec!["watercolor_v1.safetensors".to_owned()],
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
                supported_categories: vec![ModelCategory::Lora],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: Some(crate::hf::cache::LoraMetadata {
                    base_models: vec!["black-forest-labs/FLUX.2-klein-9B".to_owned()],
                    target_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
                    target_variant: Some("klein-9b".to_owned()),
                    target_label: "FLUX.2-klein 9B".to_owned(),
                    trigger_words: vec!["watercolor ink".to_owned()],
                    weight_files: vec![crate::hf::cache::CachedFileEntry {
                        path: "watercolor_v1.safetensors".to_owned(),
                        size_bytes: 242_000_000,
                    }],
                }),
            },
        ];
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        s.work_item_states
            .insert("img-001".to_owned(), WorkItemRunState::Completed);
        s.expanded_items.insert("vid-001".to_owned());
        s.select_tree_node(TreeSelection::WorkItemConfig("vid-001".to_owned()));
        s.project_files.project_total_bytes = 6_480_000;
        s.project_files.outputs_bytes = 5_240_000;
        s.project_files.assets_bytes = 1_240_000;
        demo_cat_preview(s, "outputs/orange-cat.png");
        s.system_usage = demo_usage(24.0, 18_432, 65_536, Some((42.0, 9_216, 12_288)));
        s.status_text = "Editing Tuning (Simple mode)".to_owned();
    }),
    ("audio-tuning", |s| {
        let mut proj = demo_orange_cat_project();
        if let Some(vid) = proj.work_items.get_mut(1) {
            vid.audio.enabled = true;
            vid.audio.model_id = "cvssp/audioldm2-large".to_owned();
            vid.audio.adapter = crate::project::ModelAdapter::AudioLdm2;
            vid.audio.prompt =
                "Warm crackling wood fireplace logs popping softly, quiet rhythmic cat purring in the foreground, cozy stone living room ambience".to_owned();
            vid.audio.negative_prompt =
                "harsh distortion, metallic buzz, speech, loud music".to_owned();
            vid.audio.expand_prompt = true;
            vid.audio.tuning.steps = 100;
            vid.audio.tuning.guidance_scale = Some(3.5);
        }
        s.hf_cached_models = vec![
            CachedModel {
                repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned(),
                category: ModelCategory::VideoGeneration,
                size_bytes: 34_200_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/wan22"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Wan22),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "cvssp/audioldm2-large".to_owned(),
                category: ModelCategory::AudioGeneration,
                size_bytes: 2_950_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/audioldm2"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::AudioLdm2),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "facebook/musicgen-medium".to_owned(),
                category: ModelCategory::AudioGeneration,
                size_bytes: 6_200_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/musicgen"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::MusicGen),
                supported_categories: Vec::new(),
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "studio/flux2-klein-watercolor-lora".to_owned(),
                category: ModelCategory::Lora,
                size_bytes: 242_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/klein-watercolor-lora"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: vec!["watercolor_v1.safetensors".to_owned()],
                supported: true,
                detected_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
                supported_categories: vec![ModelCategory::Lora],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: Some(crate::hf::cache::LoraMetadata {
                    base_models: vec!["black-forest-labs/FLUX.2-klein-9B".to_owned()],
                    target_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
                    target_variant: Some("klein-9b".to_owned()),
                    target_label: "FLUX.2-klein 9B".to_owned(),
                    trigger_words: vec!["watercolor ink".to_owned()],
                    weight_files: vec![crate::hf::cache::CachedFileEntry {
                        path: "watercolor_v1.safetensors".to_owned(),
                        size_bytes: 242_000_000,
                    }],
                }),
            },
        ];
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        s.work_item_states
            .insert("img-001".to_owned(), WorkItemRunState::Completed);
        s.work_item_states
            .insert("vid-001".to_owned(), WorkItemRunState::Completed);
        s.expanded_items.insert("vid-001".to_owned());
        s.expanded_audio_sections.insert("vid-001".to_owned());
        s.select_tree_node(TreeSelection::WorkItemAudioConfig("vid-001".to_owned()));
        s.preview = PreviewContent::Video {
            rel_path: "outputs/warm-firelight-clip.mp4".to_owned(),
            bytes_len: 12_800_000,
        };
        s.system_usage = demo_usage(18.0, 16_384, 65_536, Some((24.0, 5_120, 12_288)));
        s.status_text = "Editing Audio Tuning (Simple mode)".to_owned();
    }),
    ("system-config", |s| {
        let mut proj = Project::new("Editorial Studio");
        proj.system.local_llm.enabled = true;
        proj.system.local_llm.model_id = "Qwen/Qwen3-8B-GGUF".to_owned();
        s.hf_cached_models = vec![CachedModel {
            repo_id: "Qwen/Qwen3-8B-GGUF".to_owned(),
            category: ModelCategory::LocalInference,
            size_bytes: 5_030_000_000,
            snapshot_count: 1,
            path: PathBuf::from("/cache/qwen3-8b"),
            gguf_files: vec!["Qwen3-8B-Q4_K_M.gguf".to_owned()],
            gguf_variants: Vec::new(),
            mmproj_files: Vec::new(),
            cached_weight_files: Vec::new(),
            supported: true,
            detected_adapter: None,
            supported_categories: Vec::new(),
            incomplete: false,
            incomplete_bytes: 0,
            incomplete_blob_count: 0,
            pending_download_selection: None,
            lora: None,
        }];
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/editorial-studio"),
            project: proj,
        });
        s.select_tree_node(TreeSelection::SystemConfig);
        s.status_text = "Editing System Config (Simple mode)".to_owned();
    }),
    ("report", |s| {
        let mut proj = Project::new("Editorial Studio");
        let wi = WorkItem::new_video("vid-001", "Slow Zoom Clip");
        proj.work_items = vec![wi];
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/editorial-studio"),
            project: proj,
        });
        s.expanded_items.insert("vid-001".to_owned());
        let rep = ExecutionReport {
                    work_item_id: "vid-001".to_owned(),
                    work_item_name: "Slow Zoom Clip".to_owned(),
                    stage: "Python Worker (wan22)".to_owned(),
                    summary: "CUDA out of memory. Tried to allocate 1.42 GiB".to_owned(),
                    details: "Traceback (most recent call last):\n  File \"worker/main.py\", line 142, in execute_run_item\n    adapter.run_item(...)\ntorch.OutOfMemoryError: CUDA out of memory.".to_owned(),
                    exit_code: None,
                };
        s.work_item_states.insert(
            "vid-001".to_owned(),
            WorkItemRunState::Failed {
                message: rep.summary.clone(),
            },
        );
        s.work_item_reports
            .insert("vid-001".to_owned(), rep.clone());
        s.preview = PreviewContent::Report(rep);
        s.select_tree_node(TreeSelection::WorkItemPrompt("vid-001".to_owned()));
        s.status_text = "Work item `vid-001` failed: CUDA out of memory".to_owned();
    }),
    ("help", |s| {
        let proj = demo_orange_cat_project();
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        s.expanded_items.insert("img-001".to_owned());
        s.select_tree_node(TreeSelection::WorkItemPrompt("img-001".to_owned()));
        demo_cat_preview(s, "outputs/orange-cat.png");
        s.system_usage = demo_usage(14.0, 14_800, 65_536, Some((15.0, 3_600, 12_288)));
        s.active_menu = Some(MenuTab::Help);
        s.drawer_width = 430.0;
        s.kb_article_id = "models".to_owned();
        s.hardware =
            hardware::parse_nvidia_smi_csv("NVIDIA GeForce RTX 3080 Ti, 12288, 8.6", 65_536);
        s.status_text = "Knowledge Base".to_owned();
    }),
    ("preflight", |s| {
        let mut proj = demo_orange_cat_project();
        proj.system.offload_mode = OffloadMode::None;
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        demo_cat_preview(s, "outputs/orange-cat.png");
        s.hardware = Some(HardwareProfile::default());
        s.deps = DependencyReport {
            checked: true,
            venv_exists: false,
            python_bin_used: "python3".to_owned(),
            items: vec![deps::DependencyItem {
                id: std::borrow::Cow::Borrowed("torch"),
                name: std::borrow::Cow::Borrowed("PyTorch (torch)"),
                required: true,
                installed: false,
                detail: "not installed".to_owned(),
                tooltip: std::borrow::Cow::Borrowed("PyTorch"),
                update_available: None,
            }],
        };
        s.preflight_modal = Some(PreflightPromptState {
            target: PreflightRunTarget::WorkItemIds(vec!["img-001".to_owned()]),
            missing_deps: true,
            auto_adjust_preview: vec!["Offload Mode -> Group Leaf Offload".to_owned()],
            has_unadjustable_critical: true,
            warnings: vec![
                PreflightWarning {
                    severity: WarningSeverity::Critical,
                    scope: "Dependencies".to_owned(),
                    title: "PyTorch (torch) is not installed in .venv".to_owned(),
                    suggestion:
                        "Click 'Install Missing Deps' to create .venv with PyTorch and diffusers."
                            .to_owned(),
                },
                PreflightWarning {
                    severity: WarningSeverity::Critical,
                    scope: "Hardware".to_owned(),
                    title: "No supported GPU detected (CPU-only)".to_owned(),
                    suggestion: "Install NVIDIA CUDA drivers, AMD ROCm, or run on Apple Silicon."
                        .to_owned(),
                },
            ],
        });
        s.status_text = "Review hardware & dependency warnings before running".to_owned();
        s.system_usage = demo_usage(12.0, 8_192, 32_768, None);
    }),
    ("settings-deps", |s| {
        s.active_menu = Some(MenuTab::Settings);
        s.drawer_width = 360.0;
        s.hardware =
            hardware::parse_nvidia_smi_csv("NVIDIA GeForce RTX 3080 Ti, 12288, 8.6", 65_536);
        s.deps = DependencyReport {
            checked: true,
            venv_exists: false,
            python_bin_used: "python3".to_owned(),
            items: vec![
                deps::DependencyItem {
                    id: std::borrow::Cow::Borrowed("venv"),
                    name: std::borrow::Cow::Borrowed("Python .venv"),
                    required: true,
                    installed: false,
                    detail: "missing .venv/".to_owned(),
                    tooltip: std::borrow::Cow::Borrowed("Python venv"),
                    update_available: None,
                },
                deps::DependencyItem {
                    id: std::borrow::Cow::Borrowed("torch"),
                    name: std::borrow::Cow::Borrowed("PyTorch (torch)"),
                    required: true,
                    installed: false,
                    detail: "not installed".to_owned(),
                    tooltip: std::borrow::Cow::Borrowed("PyTorch"),
                    update_available: None,
                },
                deps::DependencyItem {
                    id: std::borrow::Cow::Borrowed("ffmpeg"),
                    name: std::borrow::Cow::Borrowed("FFmpeg / Video I/O"),
                    required: true,
                    installed: true,
                    detail: "ffmpeg version 7.1".to_owned(),
                    tooltip: std::borrow::Cow::Borrowed("FFmpeg"),
                    update_available: None,
                },
            ],
        };
        s.status_text = "Missing 2 deps — open Settings -> Dependencies to install".to_owned();
    }),
    ("outputs-history", |s| {
        let mut proj = demo_orange_cat_project();
        if let Some(img) = proj.work_items.first_mut() {
            img.inputs.push(WorkInput::AssetFile {
                path: "assets/hearth_ref.png".to_owned(),
                role: InputRole::Reference,
            });
            img.set_input_description(
                0,
                "Reference 1: warm stone fireplace with glowing logs and woven cream rug"
                    .to_owned(),
            );
        }
        let img_snap = proj.work_items[0].clone();
        let rec_v1 = proj.record_output_with_display_name(
            "outputs/orange-cat-v1.png".to_owned(),
            2_450_000,
            img_snap.clone(),
            Vec::new(),
            Vec::new(),
            Some("Sleeping Orange Cat · seed 8412".to_owned()),
        );
        let rec_v2 = proj.record_output_with_display_name(
            "outputs/orange-cat-v2.png".to_owned(),
            2_810_000,
            img_snap,
            Vec::new(),
            Vec::new(),
            Some("Hero Hearth Shot".to_owned()),
        );
        // Showcase virtual folders & friendly display names in both Assets and Outputs.
        let ref_folder = proj.assets_tree.create_folder(None, "Reference Photos");
        proj.assets_tree.insert_item_in_folder(
            "assets/hearth_ref.png".to_owned(),
            Some(&ref_folder),
            false,
        );
        let _ = proj.rename_asset_display_name("assets/hearth_ref.png", "Stone Fireplace Ref");
        let picks_folder = proj.outputs_tree.create_folder(None, "Selected Shots");
        proj.outputs_tree
            .insert_item_in_folder(rec_v2.id.clone(), Some(&picks_folder), false);
        let vars_folder = proj
            .outputs_tree
            .create_folder(Some(&picks_folder), "Seed Variations");
        proj.outputs_tree
            .insert_item_in_folder(rec_v1.id.clone(), Some(&vars_folder), false);
        s.project_files = ProjectFilesSnapshot {
            prompts: Vec::new(),
            assets: vec!["assets/hearth_ref.png".to_owned()],
            outputs: vec![
                "outputs/orange-cat-v1.png".to_owned(),
                "outputs/orange-cat-v2.png".to_owned(),
            ],
            file_sizes: BTreeMap::from([
                ("assets/hearth_ref.png".to_owned(), 840_000),
                ("outputs/orange-cat-v1.png".to_owned(), 2_450_000),
                ("outputs/orange-cat-v2.png".to_owned(), 2_810_000),
            ]),
            project_total_bytes: 6_100_000,
            prompts_bytes: 0,
            assets_bytes: 840_000,
            outputs_bytes: 5_260_000,
            work_item_bytes: BTreeMap::from([("img-001".to_owned(), 5_260_000)]),
            work_items_total_bytes: 6_100_000,
        };
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        // Collapse Work Items and give the tree extra height so Assets & Outputs folders and
        // history rows are completely visible alongside the active prompt editor.
        s.work_items_collapsed = true;
        s.assets_collapsed = false;
        s.outputs_collapsed = false;
        s.workspace_editor_split_frac = 0.66;
        s.select_tree_node(TreeSelection::WorkItemPrompt("img-001".to_owned()));
        demo_cat_preview(s, "outputs/orange-cat-v2.png");
        s.system_usage = demo_usage(14.0, 16_384, 65_536, Some((12.0, 3_072, 12_288)));
        s.status_text = "Retained 2 prior outputs (5.0 MB)".to_owned();
    }),
    ("networking", |s| {
        let desktop_hw =
            hardware::parse_nvidia_smi_csv("NVIDIA GeForce RTX 3080 Ti, 12288, 8.6", 65_536)
                .unwrap_or_default();
        let srv = RememberedServer {
            id: "srv-desktop-gpu".to_owned(),
            name: "Desktop RTX".to_owned(),
            host: "192.168.1.42".to_owned(),
            port: 47820,
            last_gpu_summary: desktop_hw.summary(),
            auth_token: Some("demo-lan-token-47820".to_owned()),
        };
        s.config.server.enabled = true;
        s.config.server.server_name = "Desktop RTX".to_owned();
        s.config.server.auth_token = "demo-lan-token-47820".to_owned();
        s.config.upsert_remembered_server(srv.clone());
        s.sync_settings_edits();
        s.lan_setup = LanSetupReport {
            checked: true,
            lan_ips: vec!["192.168.1.42".to_owned()],
            port: 47820,
            discovery_port: 47821,
            port_bindable: true,
            firewall_tool: "ufw (active)".to_owned(),
            firewall_ready: true,
            summary: "LAN ready at http://192.168.1.42:47820 (ufw (active)).".to_owned(),
            manual_command: None,
        };
        s.remote_server_states.insert(
            srv.id.clone(),
            RemoteServerState::Connected(Box::new(ServerInfo {
                server_id: srv.id.clone(),
                server_name: srv.name.clone(),
                hostname: "studio-desktop".to_owned(),
                app_version: "0.1.0".to_owned(),
                port: 47820,
                hardware: desktop_hw,
                deps: DependencyReport {
                    checked: true,
                    venv_exists: true,
                    python_bin_used: ".venv/bin/python".to_owned(),
                    items: Vec::new(),
                },
                cached_models: Vec::new(),
                queue: Vec::new(),
            })),
        );
        // Simulate laptop with no local GPU targeting the healthy Desktop RTX server.
        s.hardware = Some(HardwareProfile::default());
        let mut proj = demo_orange_cat_project();
        proj.system.execution_server_id = Some(srv.id);
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        s.select_tree_node(TreeSelection::SystemConfig);
        demo_cat_preview(s, "outputs/orange-cat.png");
        s.system_usage = demo_usage(18.0, 14_336, 32_768, Some((84.0, 10_854, 12_288)));
        s.coordinator_queue = vec![
            QueuedJobSummary {
                job_id: "local-0001".to_owned(),
                owner: network::JobOwner::Local,
                project_name: "Studio Pack".to_owned(),
                phase: JobPhase::Completed,
                total_items: 2,
                completed_items: 2,
                failed_items: 0,
                active_item_name: None,
                active_message: "2 done, 0 failed".to_owned(),
                active_step: 0,
                active_total: 0,
                items: vec![
                    network::QueuedJobItemSummary {
                        item_id: "loc-1".to_owned(),
                        source_work_item_id: None,
                        is_variation: false,
                        name: "Studio Backdrop".to_owned(),
                        kind_badge: "IMG".to_owned(),
                        subtitle: "FLUX.2-klein-9b-kv · seed 42 · 1024×1024".to_owned(),
                        state: WorkItemRunState::Completed,
                        output_path: Some("outputs/backdrop.png".to_owned()),
                        elapsed_ms: Some(3_400),
                        finish_seq: 1,
                        dismissed: false,
                    },
                    network::QueuedJobItemSummary {
                        item_id: "loc-2".to_owned(),
                        source_work_item_id: None,
                        is_variation: false,
                        name: "Hero Turnaround".to_owned(),
                        kind_badge: "VID".to_owned(),
                        subtitle: "Wan2.2-TI2V-5B · seed 99 · 81f".to_owned(),
                        state: WorkItemRunState::Completed,
                        output_path: Some("outputs/turnaround.mp4".to_owned()),
                        elapsed_ms: Some(18_200),
                        finish_seq: 2,
                        dismissed: false,
                    },
                ],
            },
            QueuedJobSummary {
                job_id: "remote-0002".to_owned(),
                owner: network::JobOwner::Remote {
                    client_name: "studio-laptop".to_owned(),
                    client_addr: "192.168.1.77".to_owned(),
                },
                project_name: "Orange Cat by the Fireplace".to_owned(),
                phase: JobPhase::Running,
                total_items: 3,
                completed_items: 1,
                failed_items: 0,
                active_item_name: Some("Warm Firelight Clip".to_owned()),
                active_message: "Denoising".to_owned(),
                active_step: 14,
                active_total: 30,
                items: vec![
                    network::QueuedJobItemSummary {
                        item_id: "rem-1".to_owned(),
                        source_work_item_id: None,
                        is_variation: false,
                        name: "Sleeping Orange Cat".to_owned(),
                        kind_badge: "IMG".to_owned(),
                        subtitle: "FLUX.2-klein-9b-kv · seed 42 · 1024×1024".to_owned(),
                        state: WorkItemRunState::Completed,
                        output_path: Some("outputs/orange-cat.png".to_owned()),
                        elapsed_ms: Some(4_100),
                        finish_seq: 3,
                        dismissed: false,
                    },
                    network::QueuedJobItemSummary {
                        item_id: "rem-2".to_owned(),
                        source_work_item_id: None,
                        is_variation: false,
                        name: "Warm Firelight Clip".to_owned(),
                        kind_badge: "VID".to_owned(),
                        subtitle: "Wan2.2-TI2V-5B · seed 77 · 81f · +audio".to_owned(),
                        state: WorkItemRunState::Running {
                            step: 14,
                            total: 30,
                            message: "Denoising".to_owned(),
                        },
                        output_path: None,
                        elapsed_ms: None,
                        finish_seq: 0,
                        dismissed: false,
                    },
                    network::QueuedJobItemSummary {
                        item_id: "rem-3".to_owned(),
                        source_work_item_id: None,
                        is_variation: false,
                        name: "Hearth Ambience".to_owned(),
                        kind_badge: "AUD".to_owned(),
                        subtitle: "stable-audio-open-1.0 · seed 7 · 10.0s".to_owned(),
                        state: WorkItemRunState::Queued,
                        output_path: None,
                        elapsed_ms: None,
                        finish_seq: 0,
                        dismissed: false,
                    },
                ],
            },
        ];
        s.active_menu = Some(MenuTab::Settings);
        s.drawer_width = 370.0;
        s.preview_queue_split_frac = 0.42;
        s.status_text = "Connected to LAN server: Desktop RTX".to_owned();
    }),
    ("variations", |s| {
        let proj = demo_orange_cat_project();
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        s.expanded_items.insert("img-001".to_owned());
        s.select_tree_node(TreeSelection::WorkItemConfig("img-001".to_owned()));
        demo_cat_preview(s, "outputs/orange-cat.png");
        s.system_usage = demo_usage(14.0, 11_264, 32_768, Some((0.0, 1_024, 12_288)));
        s.open_variations_modal("img-001".to_owned());
    }),
    ("post-process", |s| {
        let mut proj = demo_orange_cat_project();
        let mut post = WorkItem::new_video_post_process("post-001", "4K 60fps Master");
        post.tuning.post_process = crate::project::VideoPostProcessConfig::from_preset(
            crate::project::PostProcessPreset::Realistic4kSmooth60,
        );
        post.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "vid-001".to_owned(),
            role: InputRole::VideoClip,
        });
        post.output_path = "outputs/warm-firelight-4k60.mp4".to_owned();
        proj.work_items.push(post);
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        s.expanded_items.insert("post-001".to_owned());
        s.expanded_post_process_sections = [
            "upscale".to_owned(),
            "vfi".to_owned(),
            "face".to_owned(),
            "encoding".to_owned(),
        ]
        .into_iter()
        .collect();
        s.select_tree_node(TreeSelection::WorkItemConfig("post-001".to_owned()));
        demo_cat_preview(s, "outputs/orange-cat.png");
        s.system_usage = demo_usage(22.0, 13_400, 32_768, Some((64.0, 4_200, 12_288)));
        s.workspace_editor_split_frac = 0.34;
    }),
    ("concat", |s| {
        let mut proj = demo_orange_cat_project();
        let mut cat = WorkItem::new_concat("cat-001", "Fireplace Sequence");
        cat.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "vid-001".to_owned(),
            role: InputRole::VideoClip,
        });
        cat.inputs.push(WorkInput::AssetFile {
            path: "assets/firelight-shot2.mp4".to_owned(),
            role: InputRole::VideoClip,
        });
        cat.inputs.push(WorkInput::AssetFile {
            path: "assets/firelight-shot3.mp4".to_owned(),
            role: InputRole::VideoClip,
        });
        cat.tuning.concat.transition = crate::project::ConcatTransitionKind::Dissolve;
        cat.tuning.concat.transition_duration_s = 0.35;
        cat.tuning.concat.drop_duplicate_bridge_frame = true;
        cat.tuning
            .concat
            .set_join_override(1, Some(crate::project::ConcatTransitionKind::RifeMorph));
        cat.output_path = "outputs/fireplace-sequence.mp4".to_owned();
        proj.work_items.push(cat);
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        s.expanded_items.insert("cat-001".to_owned());
        s.select_tree_node(TreeSelection::WorkItemConfig("cat-001".to_owned()));
        demo_cat_preview(s, "outputs/orange-cat.png");
        s.system_usage = demo_usage(14.0, 10_800, 32_768, Some((0.0, 1_024, 12_288)));
        s.workspace_editor_split_frac = 0.34;
    }),
    ("lora-train", |s| {
        let mut proj = demo_orange_cat_project();
        let mut lt = WorkItem::new_lora_train("lora-001", "Orange Cat Character LoRA");
        lt.select_model(
            "black-forest-labs/FLUX.2-klein-base-9B".to_owned(),
            Some(crate::project::ModelAdapter::LoraTrain),
        );
        lt.tuning.lora_train.trigger_word = "milo9k".to_owned();
        lt.tuning.lora_train.class_token = "orange tabby cat".to_owned();
        lt.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-001".to_owned(),
            role: InputRole::TrainingSample,
        });
        lt.inputs.push(WorkInput::AssetFile {
            path: "assets/milo_portrait_front.png".to_owned(),
            role: InputRole::TrainingSample,
        });
        lt.inputs.push(WorkInput::AssetFile {
            path: "assets/milo_side_profile.png".to_owned(),
            role: InputRole::TrainingSample,
        });
        lt.input_descriptions = vec![
            String::new(),
            "milo9k orange tabby cat sitting on a sunlit windowsill, warm morning light, 85mm lens"
                .to_owned(),
            "milo9k orange tabby cat in side profile on a woven rug, soft studio sidelight"
                .to_owned(),
        ];
        lt.output_path = "outputs/milo-character.safetensors".to_owned();
        proj.work_items.push(lt);
        proj.system.vision_llm.enabled = true;
        proj.system.vision_llm.model_id = "Qwen/Qwen2.5-VL-7B-Instruct-GGUF".to_owned();
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        s.expanded_items.insert("lora-001".to_owned());
        s.select_tree_node(TreeSelection::WorkItemConfig("lora-001".to_owned()));
        let sample_path = PathBuf::from("docs/media/demo-orange-cat.jpg");
        let sample_img = if sample_path.is_file() {
            let cache = s
                .image_cache
                .get_or_insert_with(|| rune::ImageCache::new(Arc::new(|| {})));
            let img = cache.file_scaled(&sample_path, 960.0, 2.0);
            let _ = img.wait();
            Some(img)
        } else {
            None
        };
        s.preview = PreviewContent::Lora {
            rel_path: "outputs/milo-character.safetensors".to_owned(),
            bytes_len: 142_600_000,
            summary: Some(Box::new(crate::hf::cache::SafetensorsLoraSummary {
                base_model: Some("black-forest-labs/FLUX.2-klein-base-9B".to_owned()),
                architecture: Some("flux2-klein-9b".to_owned()),
                trigger_word: Some("milo9k orange tabby cat".to_owned()),
                rank: Some(16),
                alpha: Some(16),
                preset: Some("character".to_owned()),
                steps: Some(1000),
                final_loss: Some("0.04120".to_owned()),
                preview_image: Some("outputs/milo-character_preview.png".to_owned()),
                target_adapter: Some(crate::project::ModelAdapter::Flux2KleinKv),
                target_variant: Some("klein-9b".to_owned()),
                target_label: "FLUX.2-klein 9B".to_owned(),
            })),
            preview_image: sample_img,
            preview_image_rel: Some("outputs/milo-character_preview.png".to_owned()),
        };
        s.system_usage = demo_usage(34.0, 18_200, 32_768, Some((92.0, 14_800, 24_576)));
        s.workspace_editor_split_frac = 0.30;
    }),
    ("character-studio", |s| {
        let mut proj = demo_orange_cat_project();
        let mut ch = WorkItem::new_character_dataset("char-001", "Milo Character Studio");
        ch.select_model(
            "black-forest-labs/flux-3-image-klein".to_owned(),
            Some(crate::project::ModelAdapter::Flux3Klein),
        );
        ch.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-001".to_owned(),
            role: InputRole::Reference,
        });
        let cfg = &mut ch.tuning.character_dataset;
        cfg.character_name = "Milo".to_owned();
        cfg.trigger_word = "milo9k".to_owned();
        cfg.class_token = "orange tabby cat".to_owned();
        cfg.identity_summary =
            "amber eyes, distinct forehead M-mark, striped ginger tabby coat, soft white chin"
                .to_owned();
        cfg.removable_traits = "woven hearth rug, stone fireplace background".to_owned();
        cfg.concept_tags.push(crate::project::CharacterConceptTag {
            id: "tag-collar".to_owned(),
            trigger_token: "milo9k_collar".to_owned(),
            label: "Brass Bell Collar".to_owned(),
            visual_description:
                "deep forest-green woven leather collar with a tiny brushed brass bell".to_owned(),
            caption_phrase: "wearing milo9k_collar".to_owned(),
            scope: crate::project::ConceptVisibilityScope::HeadAndUp,
            target_coverage: 0.75,
            anchor_in_stage1: true,
            reference_input: None,
        });
        cfg.candidates_per_shot = 2;
        let stage1_scores = [
            ("s1-front", "out-s1-front", 101, 0.89_f32, "front"),
            (
                "s1-3q-left",
                "out-s1-3q-l",
                102,
                0.84_f32,
                "three_quarter_left",
            ),
            (
                "s1-3q-right",
                "out-s1-3q-r",
                103,
                0.82_f32,
                "three_quarter_right",
            ),
            ("s1-profile", "out-s1-prof-l", 104, 0.68_f32, "profile_left"),
            (
                "s1-profile-right",
                "out-s1-prof-r",
                105,
                0.66_f32,
                "profile_right",
            ),
            ("s1-fullbody", "out-s1-fb", 106, 0.79_f32, "front"),
            (
                "s1-fullbody-left",
                "out-s1-fb-l",
                107,
                0.72_f32,
                "profile_left",
            ),
            (
                "s1-fullbody-right",
                "out-s1-fb-r",
                108,
                0.71_f32,
                "profile_right",
            ),
        ];
        for (sid, oid, seed, sc, yaw) in stage1_scores {
            cfg.record_candidate(
                sid,
                oid.to_owned(),
                "outputs/orange-cat.png".to_owned(),
                seed,
            );
            if let Some(c) = cfg.candidates.get_mut(sid).and_then(|v| v.first_mut()) {
                c.identity_score = Some(sc);
                c.face_detected = true;
                c.face_px = 310;
                c.yaw_bucket = Some(yaw.to_owned());
            }
        }
        cfg.toggle_anchor_promotion("s1-front", "out-s1-front");
        cfg.toggle_anchor_promotion("s1-3q-left", "out-s1-3q-l");
        cfg.toggle_anchor_promotion("s1-fullbody-right", "out-s1-fb-r");
        for (idx, (sid, sc1, sc2, yaw)) in [
            ("s2-01", 0.86_f32, 0.71_f32, "front"),
            ("s2-02", 0.79_f32, 0.58_f32, "three_quarter_right"),
            ("s2-03", 0.81_f32, 0.74_f32, "three_quarter_left"),
            ("s2-04", 0.61_f32, 0.44_f32, "profile_right"),
            ("s2-05", 0.75_f32, 0.52_f32, "three_quarter_left"),
        ]
        .into_iter()
        .enumerate()
        {
            let oid1 = format!("out-{sid}-a");
            let oid2 = format!("out-{sid}-b");
            cfg.record_candidate(
                sid,
                oid1,
                "outputs/orange-cat.png".to_owned(),
                201 + idx as u64,
            );
            cfg.record_candidate(
                sid,
                oid2,
                "outputs/orange-cat.png".to_owned(),
                401 + idx as u64,
            );
            if let Some(list) = cfg.candidates.get_mut(sid) {
                list[0].identity_score = Some(sc1);
                list[0].face_detected = true;
                list[0].face_px = 260;
                list[0].yaw_bucket = Some(yaw.to_owned());
                list[1].identity_score = Some(sc2);
                list[1].face_detected = true;
                list[1].face_px = 240;
                list[1].yaw_bucket = Some(yaw.to_owned());
            }
        }
        cfg.apply_best_of_k_selection();
        proj.work_items.insert(0, ch);
        proj.system.vision_llm.enabled = true;
        proj.system.vision_llm.model_id = "Qwen/Qwen2.5-VL-7B-Instruct-GGUF".to_owned();
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        s.expanded_items.insert("char-001".to_owned());
        s.select_tree_node(TreeSelection::WorkItemConfig("char-001".to_owned()));
        demo_cat_preview(s, "outputs/orange-cat.png");
        s.system_usage = demo_usage(22.0, 12_400, 32_768, Some((18.0, 4_200, 24_576)));
        s.workspace_editor_split_frac = 0.24;
    }),
    ("story", |s| {
        let mut proj = demo_orange_cat_project();
        proj.system.local_llm.enabled = true;
        proj.system.local_llm.model_id = "Qwen/Qwen3-8B-GGUF".to_owned();

        let mut ch = WorkItem::new_character_dataset("char-elena", "Elena Ward");
        ch.select_model(
            "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
            Some(crate::project::ModelAdapter::Flux2KleinKv),
        );
        ch.tuning.character_dataset.source_story_work_item_id = Some("story-001".to_owned());

        let mut story = WorkItem::new_story("story-001", "Blackwood Manor");
        story.tuning.story.prose = "Elena Ward is a 31-year-old architectural archivist hired to catalog Blackwood Manor, a cliffside Victorian estate lashed by autumn Atlantic storms.\n\n\
The house is unlit except for flickering brass sconces, cold moonlight slicing through dusty attic gables, and the narrow beam of her brass flashlight. As she uncovers hidden blueprints in the cellar and conservatory, the atmosphere shifts from uneasy dread to sudden startled shock, fierce defensive anger, and breathless fear.\n\n\
She wears practical cold-weather layers suited to damp stone halls: a weathered dark-green waxed field coat, charcoal cable-knit turtleneck, and rain-dampened wool trousers.".to_owned();
        story.tuning.story.pack_size = crate::project::CharacterPackSize::Standard20;
        story.tuning.story.domain_choice = crate::project::StoryDomainChoice::Cinematic;
        story.tuning.story.outfit_policy = crate::project::StoryOutfitPolicy::VaryOutfits;
        story.tuning.story.hero_portrait_prompt = "Clean head-and-shoulders studio portrait of a 31-year-old woman, calm neutral expression facing camera, wearing a charcoal cable-knit turtleneck, even softbox lighting against a light-gray seamless backdrop, sharp 85mm lens focus. Cinematic 35mm film still.".to_owned();
        story.tuning.story.linked_character_work_item_id = Some("char-elena".to_owned());
        story.tuning.story.extracted_profile = Some(crate::project::StoryCharacterProfile {
            character_name: "Elena Ward".to_owned(),
            trigger_word: "elena9k".to_owned(),
            class_token: "woman".to_owned(),
            inferred_domain: Some(crate::project::CharacterDomainPreset::Cinematic),
            keep_signature_outfit: Some(false),
            immutable_traits: String::new(),
            setting_summary: "Storm-lit Victorian cliffside manor gothic horror".to_owned(),
            expression_palette: vec![
                "wide-eyed shock".to_owned(),
                "tense fear glancing over shoulder".to_owned(),
                "fierce defensive anger".to_owned(),
                "guarded uneasy dread".to_owned(),
                "startled alarm".to_owned(),
                "calm focused resolve".to_owned(),
            ],
            environments: vec![
                "candlelit Victorian hallway".to_owned(),
                "storm-lit dusty attic gable".to_owned(),
                "damp stone cellar archive".to_owned(),
                "overgrown glass conservatory at night".to_owned(),
            ],
            outfits: vec![
                "wearing a weathered dark-green waxed field coat".to_owned(),
                "wearing a charcoal cable-knit turtleneck".to_owned(),
                "wearing a rain-dampened dark wool coat and scarf".to_owned(),
            ],
            lighting_moods: vec![
                "narrow flashlight beam in darkness".to_owned(),
                "cold blue moonlight through rain-streaked glass".to_owned(),
                "flickering brass wall sconce glow".to_owned(),
            ],
            props_and_actions: vec![
                "holding a brass flashlight".to_owned(),
                "examining rolled architectural blueprints".to_owned(),
            ],
            signature_concepts: Vec::new(),
            hero_portrait_prompt: story.tuning.story.hero_portrait_prompt.clone(),
        });
        story.tuning.story.last_summary = Some(crate::project::StoryGenerationSummary {
            synthesized_shots: 20,
            fallback_shots: 0,
            defaulted_fields: vec![
                "Physical traits not specified (left blank for Hero image)".to_owned(),
            ],
            llm_model_id: "Qwen/Qwen3-8B-GGUF".to_owned(),
        });

        proj.work_items.insert(0, ch);
        proj.work_items.insert(0, story);
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/orange-cat-fireplace"),
            project: proj,
        });
        s.expanded_items.insert("story-001".to_owned());
        s.select_tree_node(TreeSelection::WorkItemConfig("story-001".to_owned()));
        s.preview = PreviewContent::Empty;
        s.system_usage = demo_usage(18.0, 10_200, 32_768, Some((12.0, 2_800, 24_576)));
        s.workspace_editor_split_frac = 0.24;
    }),
];
