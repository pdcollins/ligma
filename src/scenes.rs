//! Headless snapshot scenes for `--snap <path> --scene <name>` and README media generation.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use crate::config::RememberedServer;
use crate::deps::{self, DependencyReport};
use crate::hardware::{self, HardwareProfile, PreflightWarning, WarningSeverity};
use crate::hf::auth::{HfAuthState, TokenSource};
use crate::hf::cache::{CachedModel, ModelCategory};
use crate::hf::hub::{DownloadState, HubModelResult};
use crate::network::{self, JobPhase, LanSetupReport, QueuedJobSummary, ServerInfo};
use crate::project::{InputRole, OffloadMode, Project, ProjectHandle, WorkInput, WorkItem};
use crate::queue::WorkItemRunState;
use crate::workspace::{ExecutionReport, PreviewContent, ProjectFilesSnapshot, TreeSelection};
use crate::{MenuTab, PreflightPromptState, RemoteServerState, State};

pub(crate) type SceneEntry = (&'static str, fn(&mut State));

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
        s.active_menu = Some(MenuTab::HuggingFace);
        s.hf_auth = HfAuthState::SignedIn {
            username: "studio-user".to_owned(),
            source: TokenSource::CachedFile,
        };
        s.hf_cache_loaded = true;
        s.hf_cached_models = vec![
            CachedModel {
                repo_id: "unsloth/Qwen4-35B-A3B-GGUF".to_owned(),
                category: ModelCategory::LocalInference,
                size_bytes: 60_800_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/qwen4"),
                gguf_files: vec![
                    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf".to_owned(),
                ],
            },
            CachedModel {
                repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
                category: ModelCategory::ImageGeneration,
                size_bytes: 34_725_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux2"),
                gguf_files: Vec::new(),
            },
            CachedModel {
                repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned(),
                category: ModelCategory::VideoGeneration,
                size_bytes: 34_200_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/wan22"),
                gguf_files: Vec::new(),
            },
        ];
        s.hf_search_input.text = "flux".to_owned();
        s.hf_search_results = vec![
            HubModelResult {
                repo_id: "ideogram-ai/Ideogram-4.6-dev".to_owned(),
                pipeline_tag: Some("text-to-image".to_owned()),
                category: ModelCategory::ImageGeneration,
                downloads: 42000,
                likes: 950,
                gated: true,
            },
            HubModelResult {
                repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
                pipeline_tag: Some("text-to-image".to_owned()),
                category: ModelCategory::ImageGeneration,
                downloads: 68000,
                likes: 1400,
                gated: false,
            },
        ];
        s.status_text = "HF cache: 3 models found".to_owned();
    }),
    ("hf-scanning", |s| {
        s.active_menu = Some(MenuTab::HuggingFace);
        s.hf_cache_scanning = true;
        s.drawer_width = 400.0;
        s.hf_cached_models = vec![CachedModel {
            repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
            category: ModelCategory::ImageGeneration,
            size_bytes: 34_725_000_000,
            snapshot_count: 1,
            path: PathBuf::from("/cache/flux2"),
            gguf_files: Vec::new(),
        }];
        s.hf_download = DownloadState::Downloading {
            repo_id: "ideogram-ai/Ideogram-4.6-dev".to_owned(),
            detail: "Downloading ideogram-ai/Ideogram-4.6-dev (4/12)".to_owned(),
            progress: Some(0.62),
            cancel: Arc::new(AtomicBool::new(false)),
        };
        s.status_text = "Downloading ideogram-ai/Ideogram-4.6-dev (62%)".to_owned();
    }),
    ("light", |s| {
        s.config.dark_mode = false;
        s.config.server.server_name = "gpu-workstation".to_owned();
        s.sync_settings_edits();
        s.active_menu = Some(MenuTab::Settings);
    }),
    ("tuning", |s| {
        let mut proj = Project::new("Editorial Studio");
        let mut img = WorkItem::new_image("img-001", "Hero Portrait");
        img.expand_prompt = true;
        let mut vid = WorkItem::new_video("vid-001", "Slow Zoom Clip");
        vid.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-001".to_owned(),
            role: InputRole::FirstFrame,
        });
        proj.work_items = vec![img, vid];
        proj.system.local_llm.enabled = true;
        proj.system.local_llm.model_id = "unsloth/Qwen4-35B-A3B-GGUF".to_owned();
        s.hf_cached_models = vec![
            CachedModel {
                repo_id: "unsloth/Qwen4-35B-A3B-GGUF".to_owned(),
                category: ModelCategory::LocalInference,
                size_bytes: 60_800_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/qwen4"),
                gguf_files: vec![
                    "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf".to_owned(),
                ],
            },
            CachedModel {
                repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
                category: ModelCategory::ImageGeneration,
                size_bytes: 34_725_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux2"),
                gguf_files: Vec::new(),
            },
            CachedModel {
                repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned(),
                category: ModelCategory::VideoGeneration,
                size_bytes: 34_200_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/wan22"),
                gguf_files: Vec::new(),
            },
        ];
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/editorial-studio"),
            project: proj,
        });
        s.expanded_items.insert("img-001".to_owned());
        s.expanded_items.insert("vid-001".to_owned());
        s.select_tree_node(TreeSelection::WorkItemConfig("vid-001".to_owned()));
        s.status_text = "Editing Tuning (Simple mode)".to_owned();
    }),
    ("system-config", |s| {
        let mut proj = Project::new("Editorial Studio");
        proj.system.local_llm.enabled = true;
        proj.system.local_llm.model_id = "unsloth/Qwen4-35B-A3B-GGUF".to_owned();
        s.hf_cached_models = vec![CachedModel {
            repo_id: "unsloth/Qwen4-35B-A3B-GGUF".to_owned(),
            category: ModelCategory::LocalInference,
            size_bytes: 60_800_000_000,
            snapshot_count: 1,
            path: PathBuf::from("/cache/qwen4"),
            gguf_files: vec!["UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf".to_owned()],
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
            WorkItemRunState::Failed(rep.summary.clone()),
        );
        s.work_item_reports
            .insert("vid-001".to_owned(), rep.clone());
        s.preview = PreviewContent::Report(rep);
        s.select_tree_node(TreeSelection::WorkItemPrompt("vid-001".to_owned()));
        s.status_text = "Work item `vid-001` failed: CUDA out of memory".to_owned();
    }),
    ("help", |s| {
        s.active_menu = Some(MenuTab::Help);
        s.drawer_width = 430.0;
        s.kb_article_id = "models".to_owned();
        s.hardware =
            hardware::parse_nvidia_smi_csv("NVIDIA GeForce RTX 3080 Ti, 12288, 8.6", 65_536);
        s.status_text = "Knowledge Base".to_owned();
    }),
    ("preflight", |s| {
        let mut proj = Project::new("Editorial Studio");
        proj.system.offload_mode = OffloadMode::None;
        proj.work_items = vec![WorkItem::new_image("img-001", "Hero Portrait")];
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/editorial-studio"),
            project: proj,
        });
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
            }],
        };
        s.preflight_modal = Some(PreflightPromptState {
            target_ids: vec!["img-001".to_owned()],
            missing_deps: true,
            auto_adjust_preview: vec!["Offload Mode -> Group Leaf Offload".to_owned()],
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
                },
                deps::DependencyItem {
                    id: std::borrow::Cow::Borrowed("torch"),
                    name: std::borrow::Cow::Borrowed("PyTorch (torch)"),
                    required: true,
                    installed: false,
                    detail: "not installed".to_owned(),
                    tooltip: std::borrow::Cow::Borrowed("PyTorch"),
                },
                deps::DependencyItem {
                    id: std::borrow::Cow::Borrowed("ffmpeg"),
                    name: std::borrow::Cow::Borrowed("FFmpeg / Video I/O"),
                    required: true,
                    installed: true,
                    detail: "ffmpeg version 7.1".to_owned(),
                    tooltip: std::borrow::Cow::Borrowed("FFmpeg"),
                },
            ],
        };
        s.status_text = "Missing 2 deps — open Settings -> Dependencies to install".to_owned();
    }),
    ("outputs-history", |s| {
        let mut proj = Project::new("Editorial Studio");
        let mut img = WorkItem::new_image("img-001", "Hero Portrait");
        img.inputs.push(WorkInput::AssetFile {
            path: "assets/model_ref.png".to_owned(),
            role: InputRole::Reference,
        });
        let mut vid = WorkItem::new_video("vid-001", "Slow Zoom Clip");
        vid.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-001".to_owned(),
            role: InputRole::FirstFrame,
        });
        proj.work_items = vec![img.clone(), vid.clone()];
        proj.record_output(
            "outputs/img-001.png".to_owned(),
            2_450_000,
            img.clone(),
            Vec::new(),
        );
        proj.record_output(
            "outputs/img-001_r2.png".to_owned(),
            2_810_000,
            img,
            Vec::new(),
        );
        s.project_files = ProjectFilesSnapshot {
            prompts: Vec::new(),
            assets: vec!["assets/model_ref.png".to_owned()],
            outputs: vec![
                "outputs/img-001.png".to_owned(),
                "outputs/img-001_r2.png".to_owned(),
            ],
            file_sizes: BTreeMap::from([
                ("assets/model_ref.png".to_owned(), 840_000),
                ("outputs/img-001.png".to_owned(), 2_450_000),
                ("outputs/img-001_r2.png".to_owned(), 2_810_000),
            ]),
            project_total_bytes: 6_100_000,
            prompts_bytes: 0,
            assets_bytes: 840_000,
            outputs_bytes: 5_260_000,
            work_item_bytes: BTreeMap::from([("img-001".to_owned(), 5_260_000)]),
        };
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/editorial-studio"),
            project: proj,
        });
        s.expanded_items.insert("img-001".to_owned());
        s.expanded_items.insert("vid-001".to_owned());
        s.preview = PreviewContent::PendingUpstream {
            upstream_name: "Hero Portrait".to_owned(),
            expected_path: "outputs/img-001_r2.png".to_owned(),
        };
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
        };
        s.config.server.enabled = true;
        s.config.server.server_name = "Desktop RTX".to_owned();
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
                hostname: "arch-desktop".to_owned(),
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
        let mut proj = Project::new("Laptop Offload Demo");
        proj.system.execution_server_id = Some(srv.id);
        proj.work_items = vec![WorkItem::new_image("img-001", "Hero Portrait")];
        s.active_project = Some(ProjectHandle {
            root: PathBuf::from("/projects/laptop-offload"),
            project: proj,
        });
        s.select_tree_node(TreeSelection::SystemConfig);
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
            },
            QueuedJobSummary {
                job_id: "remote-0002".to_owned(),
                owner: network::JobOwner::Remote {
                    client_name: "studio-laptop".to_owned(),
                    client_addr: "192.168.1.77".to_owned(),
                },
                project_name: "Laptop Offload Demo".to_owned(),
                phase: JobPhase::Running,
                total_items: 3,
                completed_items: 1,
                failed_items: 0,
                active_item_name: Some("Hero Portrait".to_owned()),
                active_message: "Denoising".to_owned(),
                active_step: 4,
                active_total: 8,
            },
        ];
        s.active_menu = Some(MenuTab::Settings);
        s.drawer_width = 370.0;
        s.status_text = "Connected to LAN server: Desktop RTX".to_owned();
    }),
];
