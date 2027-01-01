use std::collections::BTreeMap;
use std::path::PathBuf;

use rune::{Env, Runtime, TextEdit};

use crate::config::AppConfig;
use crate::deps::{self, DependencyReport};
use crate::hardware::{self, HardwareProfile};
use crate::hf::auth::{HfAuthState, TokenSource};
use crate::hf::cache::{CachedModel, ModelCategory};
use crate::hf::hub::HubModelResult;
use crate::network::{self, JobPhase, QueuedJobSummary, ServerInfo};
use crate::project::{
    self, InputRole, ModelAdapter, OffloadMode, Project, ProjectHandle, WorkInput, WorkItem,
};
use crate::queue;
use crate::ui::view;
use crate::worker::QueueRunEvent;
use crate::workspace::{ConfigEditMode, ExecutionReport, ProjectFilesSnapshot, TreeSelection};
use crate::{
    AppEvent, ContextMenuState, ContextMenuTarget, LigmaDragItem, MenuTab, State,
    slugify_folder_name,
};

fn new_runtime() -> Runtime<State> {
    let env = Env {
        system_dark: true,
        scale: 2.0,
    };
    let mut rt = Runtime::new(State::default(), view, (1120.0, 720.0), env);
    rt.frame(0.0);
    rt
}

#[test]
fn shell_layout_regions_and_spatial_ordering() {
    let rt = new_runtime();

    assert_eq!(rt.state.title_text(), "ligma - Untitled");
    assert_eq!(rt.state.status_text, "Ready");
    assert!(rt.find("app-logo-icon").is_some());
    assert!(rt.find("menu-drawer").is_none());

    let (title_r, _) = rt.presented("title-bar").unwrap();
    let (body_r, _) = rt.presented("shell-body").unwrap();
    let (status_r, _) = rt.presented("status-bar").unwrap();
    assert!(title_r[1] < body_r[1]);
    assert!(body_r[1] + body_r[3] <= status_r[1] + 2.0);
    assert!(status_r[1] + status_r[3] <= 720.5);
    assert!(title_r[2] >= 1119.0);

    let (rail_r, _) = rt.presented("menu-bar").unwrap();
    let (ws_r, _) = rt.presented("workspace-panel").unwrap();
    let (pv_r, _) = rt.presented("preview-panel").unwrap();
    assert!(rt.find("workspace-split-handle").is_some());
    assert!(rail_r[0] < ws_r[0]);
    assert!(ws_r[0] + ws_r[2] <= pv_r[0] + 2.0);
    assert!((ws_r[2] - pv_r[2]).abs() <= 2.0);
    assert!(pv_r[0] + pv_r[2] <= 1120.5);
}

#[test]
fn menu_rail_pins_settings_above_projects_and_switches_tabs() {
    let mut rt = new_runtime();
    let (set_r, _) = rt.presented("menu-settings").unwrap();
    let (proj_r, _) = rt.presented("menu-projects").unwrap();
    assert!(
        set_r[1] < proj_r[1],
        "Settings gear must stay above Projects"
    );

    let (px, py) = rt.find("menu-projects").unwrap();
    rt.pointer_down(px, py);
    rt.pointer_up(px, py);
    rt.frame(1.0 / 60.0);
    assert_eq!(rt.state.active_menu, Some(MenuTab::Projects));
    assert!(rt.find("projects-drawer").is_some());
    assert!(rt.find("drawer-resize-handle").is_some());

    let (sx, sy) = rt.find("menu-settings").unwrap();
    rt.pointer_down(sx, sy);
    rt.pointer_up(sx, sy);
    rt.frame(1.0 / 60.0);
    assert_eq!(rt.state.active_menu, Some(MenuTab::Settings));
    assert!(rt.find("settings-drawer").is_some());

    let (sx, sy) = rt.find("menu-settings").unwrap();
    rt.pointer_down(sx, sy);
    rt.pointer_up(sx, sy);
    rt.frame(1.0 / 60.0);
    assert_eq!(rt.state.active_menu, None);
    assert!(rt.find("menu-drawer").is_none());
}

#[test]
fn new_project_modal_opens_validates_and_closes() {
    let mut rt = new_runtime();
    let (px, py) = rt.find("menu-projects").unwrap();
    rt.pointer_down(px, py);
    rt.pointer_up(px, py);
    for _ in 0..30 {
        rt.frame(1.0 / 60.0);
    }

    let (nx, ny) = rt.find("project-new-modal-btn").unwrap();
    rt.pointer_down(nx, ny);
    rt.pointer_up(nx, ny);
    rt.frame(1.0 / 60.0);
    assert!(rt.state.new_project_modal_open);
    assert!(rt.find("new-project-modal").is_some());
    assert!(rt.find("modal-project-browse").is_some());

    // Submitting with empty name surfaces inline validation error.
    let (cx, cy) = rt.find("modal-project-create").unwrap();
    rt.pointer_down(cx, cy);
    rt.pointer_up(cx, cy);
    rt.frame(1.0 / 60.0);
    assert!(rt.state.new_project_error.is_some());

    // Cancel closes modal.
    let (kx, ky) = rt.find("modal-project-cancel").unwrap();
    rt.pointer_down(kx, ky);
    rt.pointer_up(kx, ky);
    rt.frame(1.0 / 60.0);
    assert!(!rt.state.new_project_modal_open);
    assert!(rt.find("new-project-modal").is_none());
}

#[test]
fn slugify_and_resolved_project_dir_behave_predictably() {
    assert_eq!(
        slugify_folder_name("Winter Poster 2026!"),
        "winter-poster-2026"
    );
    let mut s = State::default();
    s.project_new_name.text = "Winter Poster".to_owned();
    s.project_new_dir.text = "/home/user/Projects".to_owned();
    assert_eq!(
        s.resolved_new_project_dir(),
        Some(PathBuf::from("/home/user/Projects/winter-poster"))
    );
}

#[test]
fn project_events_update_title_linked_list_and_unlink() {
    let mut rt = new_runtime();
    let handle = ProjectHandle {
        root: PathBuf::from("/tmp/demo-project"),
        project: Project::new("Demo Project"),
    };
    assert!(rt.state.apply_event(AppEvent::ProjectOpened(Ok(handle))));
    let (px, py) = rt.find("menu-projects").unwrap();
    rt.pointer_down(px, py);
    rt.pointer_up(px, py);
    rt.frame(1.0 / 60.0);

    assert_eq!(rt.state.title_text(), "ligma - Demo Project");
    assert_eq!(rt.state.config.linked_projects.len(), 1);
    assert!(rt.find("linked-project-0").is_some());
    assert!(rt.find("project-export-bundle-btn").is_some());
    assert!(rt.find("project-save-btn").is_none());
    assert!(rt.find("project-open-browse-btn").is_none());

    let (ux, uy) = rt.find("project-unlink-0").unwrap();
    rt.pointer_down(ux, uy);
    rt.pointer_up(ux, uy);
    rt.frame(1.0 / 60.0);
    assert!(rt.state.config.linked_projects.is_empty());
    assert_eq!(rt.state.title_text(), "ligma - Untitled");
}

#[test]
fn theme_switch_toggles_dark_mode_and_updates_status() {
    let mut rt = new_runtime();
    let (x, y) = rt.find("menu-settings").unwrap();
    rt.pointer_down(x, y);
    rt.pointer_up(x, y);
    rt.frame(1.0 / 60.0);

    assert!(rt.state.config.dark_mode);
    let (sx, sy) = rt.find("theme-switch").unwrap();
    rt.pointer_down(sx, sy);
    rt.pointer_up(sx, sy);
    rt.frame(1.0 / 60.0);
    assert!(!rt.state.config.dark_mode);
    assert_eq!(rt.state.status_text, "Theme: Light");
}

#[test]
fn hf_menu_toggles_and_clears_token_on_submit() {
    let mut rt = new_runtime();
    let (proj_r, _) = rt.presented("menu-projects").unwrap();
    let (hf_r, _) = rt.presented("menu-hf").unwrap();
    assert!(proj_r[1] < hf_r[1], "HF menu sits below Projects");

    let (hx, hy) = rt.find("menu-hf").unwrap();
    rt.pointer_down(hx, hy);
    rt.pointer_up(hx, hy);
    rt.frame(1.0 / 60.0);
    assert_eq!(rt.state.active_menu, Some(MenuTab::HuggingFace));
    assert!(rt.find("hf-drawer").is_some());
    assert!(rt.find("hf-oauth-signin-btn").is_some());
    assert!(rt.find("hf-token-fallback-toggle").is_some());
    assert!(
        rt.find("hf-token-input").is_none(),
        "manual token paste should stay collapsed until toggled"
    );

    let (tx_btn, ty_btn) = rt.find("hf-token-fallback-toggle").unwrap();
    rt.pointer_down(tx_btn, ty_btn);
    rt.pointer_up(tx_btn, ty_btn);
    rt.frame(0.5);
    assert!(rt.find("hf-token-input").is_some());
    assert!(rt.find("hf-login-btn").is_some());

    rt.state.hf_token_input.replace_str("hf_secret_123");
    let (lx, ly) = rt.find("hf-login-btn").unwrap();
    rt.pointer_down(lx, ly);
    rt.pointer_up(lx, ly);
    rt.frame(1.0 / 60.0);
    assert!(rt.state.hf_token_input.is_empty());
    assert_eq!(rt.state.hf_auth, HfAuthState::Verifying);

    assert!(
        rt.state
            .apply_event(AppEvent::HfAuthUpdated(HfAuthState::SignedIn {
                username: "studio-user".to_owned(),
                source: TokenSource::Keychain,
            }))
    );
    let (hx, hy) = rt.find("menu-hf").unwrap();
    rt.pointer_down(hx, hy);
    rt.pointer_up(hx, hy);
    rt.frame(1.0 / 60.0);
    let (hx, hy) = rt.find("menu-hf").unwrap();
    rt.pointer_down(hx, hy);
    rt.pointer_up(hx, hy);
    rt.frame(1.0 / 60.0);
    assert!(rt.find("hf-logout-btn").is_some());
    assert!(rt.find("hf-cat-local").is_some());
    assert!(rt.find("hf-cat-image").is_some());
    assert!(rt.find("hf-cat-video").is_some());
    assert!(rt.find("hf-cache-refresh").is_some());

    assert!(
        rt.state
            .apply_event(AppEvent::HfCacheScanned(Ok(vec![CachedModel {
                repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
                category: ModelCategory::ImageGeneration,
                size_bytes: 1024,
                snapshot_count: 1,
                path: PathBuf::from("/tmp/flux"),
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
            }])))
    );
    let (hx, hy) = rt.find("menu-hf").unwrap();
    rt.pointer_down(hx, hy);
    rt.pointer_up(hx, hy);
    rt.frame(1.0 / 60.0);
    let (hx, hy) = rt.find("menu-hf").unwrap();
    rt.pointer_down(hx, hy);
    rt.pointer_up(hx, hy);
    rt.frame(1.0 / 60.0);
    assert!(rt.find("hf-col-resize-hf-cat-image").is_some());
    assert!(rt.find("hf-delete-hf-cat-image-0").is_some());
    assert_eq!(rt.state.hf_cached_models.len(), 1);
    assert_eq!(rt.state.status_text, "HF cache: 1 models found");

    // Clicking delete opens confirmation modal; confirming removes the entry.
    let (dx, dy) = rt.find("hf-delete-hf-cat-image-0").unwrap();
    rt.pointer_down(dx, dy);
    rt.pointer_up(dx, dy);
    rt.frame(1.0 / 60.0);
    assert!(rt.find("hf-delete-modal").is_some());
    let (cx, cy) = rt.find("hf-delete-confirm").unwrap();
    rt.pointer_down(cx, cy);
    rt.pointer_up(cx, cy);
    rt.frame(1.0 / 60.0);
    assert!(rt.find("hf-delete-modal").is_none());
    assert!(rt.state.hf_cached_models.is_empty());
}

#[test]
fn hf_search_filters_and_download_lifecycle_work() {
    let mut rt = new_runtime();
    rt.state.hf_search_results = vec![
        HubModelResult {
            repo_id: "ideogram-ai/Ideogram-4.6-dev".to_owned(),
            pipeline_tag: Some("text-to-image".to_owned()),
            category: ModelCategory::ImageGeneration,
            downloads: 40000,
            likes: 900,
            gated: true,
            supported: true,
            supported_categories: vec![ModelCategory::ImageGeneration],
            lora: None,
        },
        HubModelResult {
            repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned(),
            pipeline_tag: Some("image-to-video".to_owned()),
            category: ModelCategory::VideoGeneration,
            downloads: 20000,
            likes: 500,
            gated: false,
            supported: true,
            supported_categories: vec![ModelCategory::VideoGeneration],
            lora: None,
        },
        HubModelResult {
            repo_id: "openai/whisper-large-v3".to_owned(),
            pipeline_tag: Some("automatic-speech-recognition".to_owned()),
            category: ModelCategory::Other,
            downloads: 90000,
            likes: 3000,
            gated: false,
            supported: false,
            supported_categories: vec![ModelCategory::Other],
            lora: None,
        },
    ];

    let (hx, hy) = rt.find("menu-hf").unwrap();
    rt.pointer_down(hx, hy);
    rt.pointer_up(hx, hy);
    rt.frame(1.0 / 60.0);

    assert!(rt.find("hf-search-input").is_some());
    assert!(rt.find("hf-result-0").is_some());
    assert!(rt.find("hf-result-1").is_some());

    let (vx, vy) = rt.find("hf-filter-video").unwrap();
    rt.pointer_down(vx, vy);
    rt.pointer_up(vx, vy);
    rt.frame(1.0 / 60.0);
    assert_eq!(
        rt.state.hf_search_filter,
        Some(ModelCategory::VideoGeneration)
    );
    assert!(rt.find("hf-result-0").is_some());
    assert!(rt.find("hf-result-1").is_none());

    // Clicking the model expands the inline variant inspector (loading state first).
    rt.click("hf-result-toggle-0");
    assert_eq!(
        rt.state.hf_expanded_repo.as_deref(),
        Some("Wan-AI/Wan2.2-TI2V-5B-Diffusers")
    );
    assert!(rt.find("hf-variant-inspector").is_some());

    // Simulate HF tree manifest arrival -> exact size & Download button appear.
    let manifest = crate::hf::variants::build_repo_manifest(
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        &[
            crate::hf::variants::RepoFileEntry {
                path: "model_index.json".to_owned(),
                size_bytes: 512,
            },
            crate::hf::variants::RepoFileEntry {
                path: "transformer/diffusion_pytorch_model.safetensors".to_owned(),
                size_bytes: 11_000_000_000,
            },
        ],
    );
    rt.state.apply_event(AppEvent::HfManifestFetched {
        repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned(),
        result: Ok(manifest),
    });
    // Trigger a frame rebuild (direct `rt.state` edits don't flag Rune dirty without an input).
    rt.click("hf-result-toggle-0");
    rt.click("hf-result-toggle-0");

    rt.click("hf-variant-get-0");
    assert!(rt.state.hf_download.is_downloading());
    assert!(rt.find("hf-download-cancel").is_some());

    rt.click("hf-download-cancel");
    assert!(!rt.state.hf_download.is_downloading());
    assert!(rt.state.status_text.contains("Cancelled"));
}

#[test]
fn hf_variant_inspector_filters_mmproj_targeted_download_and_variant_delete_work() {
    const GIB: u64 = 1024 * 1024 * 1024;
    let repo_id = "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF";
    let manifest = crate::hf::variants::build_repo_manifest(
        repo_id,
        &[
            crate::hf::variants::RepoFileEntry {
                path: "config.json".to_owned(),
                size_bytes: 2048,
            },
            crate::hf::variants::RepoFileEntry {
                path: "mmproj-BF16.gguf".to_owned(),
                size_bytes: GIB,
            },
            crate::hf::variants::RepoFileEntry {
                path: "mmproj-F16.gguf".to_owned(),
                size_bytes: GIB,
            },
            crate::hf::variants::RepoFileEntry {
                path: "model-IQ2_S.gguf".to_owned(),
                size_bytes: 13 * GIB,
            },
            crate::hf::variants::RepoFileEntry {
                path: "model-IQ3_S.gguf".to_owned(),
                size_bytes: 16 * GIB,
            },
            crate::hf::variants::RepoFileEntry {
                path: "UD-Q4_K_M/model-UD-Q4_K_M-00001-of-00002.gguf".to_owned(),
                size_bytes: 20 * GIB,
            },
            crate::hf::variants::RepoFileEntry {
                path: "UD-Q4_K_M/model-UD-Q4_K_M-00002-of-00002.gguf".to_owned(),
                size_bytes: 15 * GIB,
            },
            crate::hf::variants::RepoFileEntry {
                path: "model-Q5_K_M.gguf".to_owned(),
                size_bytes: 42 * GIB,
            },
            crate::hf::variants::RepoFileEntry {
                path: "model-Q6_K.gguf".to_owned(),
                size_bytes: 51 * GIB,
            },
            crate::hf::variants::RepoFileEntry {
                path: "model-Q8_0.gguf".to_owned(),
                size_bytes: 60 * GIB,
            },
            crate::hf::variants::RepoFileEntry {
                path: "model-BF16.gguf".to_owned(),
                size_bytes: 113 * GIB,
            },
        ],
    );

    let mut init = State {
        active_menu: Some(MenuTab::HuggingFace),
        drawer_width: 440.0,
        hardware: crate::hardware::parse_nvidia_smi_csv(
            "NVIDIA GeForce RTX 3080 Ti, 12288, 8.6",
            65_536,
        ),
        hf_search_input: TextEdit::new(repo_id),
        hf_search_results: vec![HubModelResult {
            repo_id: repo_id.to_owned(),
            pipeline_tag: Some("text-generation".to_owned()),
            category: ModelCategory::LocalInference,
            downloads: 18_500,
            likes: 410,
            gated: false,
            supported: true,
            supported_categories: vec![ModelCategory::LocalInference],
            lora: None,
        }],
        hf_cached_models: vec![CachedModel {
            repo_id: repo_id.to_owned(),
            category: ModelCategory::LocalInference,
            size_bytes: 13 * GIB,
            snapshot_count: 1,
            path: PathBuf::from("/tmp/huihui"),
            gguf_files: vec!["model-IQ2_S.gguf".to_owned()],
            gguf_variants: vec![crate::hf::cache::CachedGgufVariant {
                label: "IQ2_S".to_owned(),
                primary_file: "model-IQ2_S.gguf".to_owned(),
                files: vec!["model-IQ2_S.gguf".to_owned()],
                size_bytes: 13 * GIB,
                incomplete: false,
            }],
            mmproj_files: Vec::new(),
            cached_weight_files: vec!["model-IQ2_S.gguf".to_owned()],
            supported: true,
            detected_adapter: None,
            supported_categories: vec![ModelCategory::LocalInference],
            incomplete: false,
            incomplete_bytes: 0,
            incomplete_blob_count: 0,
            pending_download_selection: None,
            lora: None,
        }],
        ..State::default()
    };
    init.hf_manifests.insert(
        repo_id.to_owned(),
        crate::RepoManifestState::Ready(manifest),
    );

    let mut rt = Runtime::new(
        init,
        view,
        (1280.0, 1400.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt.frame(0.0);

    // Expand the search result and verify Recommended card, mmproj toggle (default ON), and bit pills.
    rt.click("hf-result-toggle-0");
    assert!(rt.find("hf-variant-inspector").is_some());
    assert!(rt.find("hf-variant-recommended").is_some());
    assert!(rt.find("hf-mmproj-toggle").is_some());
    assert!(rt.state.hf_include_mmproj);
    assert!(rt.find("hf-bucket-4b").is_some());

    // Filter to 4-bit variants only.
    rt.click("hf-bucket-4b");
    assert_eq!(
        rt.state.hf_variant_bucket_filter,
        Some(crate::hf::variants::QuantBucket::Bit4)
    );

    // Toggle mmproj OFF before downloading -> targeted selection must include ONLY the 2 UD-Q4_K_M shards + config.json!
    rt.click("hf-mmproj-toggle");
    assert!(!rt.state.hf_include_mmproj);

    rt.click("hf-variant-rec-get");
    assert!(rt.state.hf_download.is_downloading());
    assert_eq!(rt.state.hf_download.active_variant(), Some("UD-Q4_K_M"));
    let sel = rt.state.hf_last_download_selection.get(repo_id).unwrap();
    match sel {
        crate::hf::hub::DownloadSelection::Files { files, .. } => {
            assert!(files.contains(&"UD-Q4_K_M/model-UD-Q4_K_M-00001-of-00002.gguf".to_owned()));
            assert!(files.contains(&"UD-Q4_K_M/model-UD-Q4_K_M-00002-of-00002.gguf".to_owned()));
            assert!(!files.iter().any(|f| f.contains("BF16")));
            assert!(!files.iter().any(|f| f.contains("mmproj")));
        }
        other => panic!("expected targeted Files selection, got {other:?}"),
    }

    // Expand the cached repo in DOWNLOADED MODELS and trigger per-variant delete modal.
    rt.click("hf-cached-toggle-hf-cat-local-0");
    assert!(rt.find("hf-cached-variant-del-hf-cat-local-0-0").is_some());
    rt.click("hf-cached-variant-del-hf-cat-local-0-0");
    assert!(rt.find("hf-delete-variant-modal").is_some());
    rt.click("hf-delete-variant-confirm");
    assert!(rt.find("hf-delete-variant-modal").is_none());
    assert!(rt.state.hf_cached_models.is_empty());
}

#[test]
fn hf_incomplete_gguf_resume_never_falls_back_to_full_repo_and_cleans_partial_blobs() {
    const GIB: u64 = 1024 * 1024 * 1024;
    let repo_id = "huihui-ai/Huihui-Qwen4-35B-A3B-abliterated-GGUF";
    let init = State {
        active_menu: Some(MenuTab::HuggingFace),
        drawer_width: 440.0,
        hf_cached_models: vec![CachedModel {
            repo_id: repo_id.to_owned(),
            category: ModelCategory::LocalInference,
            size_bytes: 30 * GIB,
            snapshot_count: 1,
            path: PathBuf::from("/tmp/huihui-partial"),
            gguf_files: Vec::new(),
            gguf_variants: vec![crate::hf::cache::CachedGgufVariant {
                label: "UD-Q4_K_M".to_owned(),
                primary_file: "UD-Q4_K_M/model-UD-Q4_K_M-00002-of-00002.gguf".to_owned(),
                files: vec!["UD-Q4_K_M/model-UD-Q4_K_M-00002-of-00002.gguf".to_owned()],
                size_bytes: 11 * GIB,
                incomplete: true,
            }],
            mmproj_files: vec![crate::hf::cache::CachedFileEntry {
                path: "mmproj-BF16.gguf".to_owned(),
                size_bytes: GIB,
            }],
            cached_weight_files: vec![
                "UD-Q4_K_M/model-UD-Q4_K_M-00002-of-00002.gguf".to_owned(),
                "mmproj-BF16.gguf".to_owned(),
            ],
            supported: true,
            detected_adapter: None,
            supported_categories: vec![ModelCategory::LocalInference],
            incomplete: true,
            incomplete_bytes: 18 * GIB,
            incomplete_blob_count: 2,
            pending_download_selection: None,
            lora: None,
        }],
        ..State::default()
    };

    let mut rt = Runtime::new(
        init,
        view,
        (1280.0, 1200.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt.frame(0.0);

    // Clicking `Incomplete · Resume` without in-memory or persisted selection MUST reconstruct
    // only UD-Q4_K_M's shards — NEVER `DownloadSelection::FullRepo`!
    rt.click("hf-incomplete-hf-cat-local-0");
    assert!(rt.state.hf_download.is_downloading());
    assert_eq!(rt.state.hf_download.active_variant(), Some("UD-Q4_K_M"));
    match rt.state.hf_last_download_selection.get(repo_id).unwrap() {
        crate::hf::hub::DownloadSelection::Files { files, .. } => {
            assert_eq!(
                files,
                &vec![
                    "UD-Q4_K_M/model-UD-Q4_K_M-00001-of-00002.gguf".to_owned(),
                    "UD-Q4_K_M/model-UD-Q4_K_M-00002-of-00002.gguf".to_owned(),
                ]
            );
        }
        other => panic!("expected targeted shard resume, got {other:?}"),
    }
    rt.click("hf-download-cancel");

    // Expand cached repo -> verify partial blobs row & inline variant Resume + Clean button!
    rt.click("hf-cached-toggle-hf-cat-local-0");
    assert!(
        rt.find("hf-cached-variant-resume-hf-cat-local-0-0")
            .is_some()
    );
    assert!(rt.find("hf-cached-incomplete-row-hf-cat-local-0").is_some());
    rt.click("hf-cached-clean-incomplete-hf-cat-local-0");
    assert_eq!(rt.state.hf_cached_models[0].incomplete_bytes, 0);
    assert_eq!(rt.state.hf_cached_models[0].incomplete_blob_count, 0);
    assert_eq!(rt.state.hf_cached_models[0].size_bytes, 12 * GIB);
}

#[test]
fn workspace_horizontal_split_tree_chaining_and_editor_apply_work() {
    let mut init_state = State::default();
    let handle = ProjectHandle {
        root: PathBuf::from("/tmp/ws-test"),
        project: Project::new("WS Test"),
    };
    assert!(init_state.apply_event(AppEvent::ProjectOpened(Ok(handle))));
    let mut rt = Runtime::new(
        init_state,
        view,
        (1120.0, 1120.0),
        Env {
            system_dark: true,
            scale: 2.0,
        },
    );
    rt.frame(1.0 / 60.0);

    // Verify horizontal split ordering: tree above horizontal handle above editor.
    let (tree_r, _) = rt.presented("workspace-tree").unwrap();
    let (handle_r, _) = rt.presented("workspace-horizontal-handle").unwrap();
    let (editor_r, _) = rt.presented("workspace-editor").unwrap();
    assert!(tree_r[1] < handle_r[1]);
    assert!(handle_r[1] < editor_r[1]);

    // Add an Image item and a Video item, then chain Image output into Video.
    rt.state.hf_cached_models.push(CachedModel {
        repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
        category: ModelCategory::ImageGeneration,
        size_bytes: 18_000_000_000,
        snapshot_count: 1,
        path: PathBuf::from("/tmp/flux2-klein"),
        gguf_files: Vec::new(),
        gguf_variants: Vec::new(),
        mmproj_files: Vec::new(),
        cached_weight_files: Vec::new(),
        supported: true,
        detected_adapter: Some(ModelAdapter::Flux2KleinKv),
        supported_categories: vec![ModelCategory::ImageGeneration],
        incomplete: false,
        incomplete_bytes: 0,
        incomplete_blob_count: 0,
        pending_download_selection: None,
        lora: None,
    });
    let (ix, iy) = rt.find("wi-add-image").unwrap();
    rt.pointer_down(ix, iy);
    rt.pointer_up(ix, iy);
    rt.frame(1.0 / 60.0);

    let (vx, vy) = rt.find("wi-add-video").unwrap();
    rt.pointer_down(vx, vy);
    rt.pointer_up(vx, vy);
    rt.frame(1.0 / 60.0);

    let proj = &rt.state.active_project.as_ref().unwrap().project;
    assert_eq!(proj.work_items.len(), 2);
    assert!(proj.work_items[0].model_id.is_empty());
    assert!(proj.work_items[1].model_id.is_empty());
    assert!(proj.work_items[1].audio.model_id.is_empty());
    let first_id = proj.work_items[0].id.clone();
    assert_eq!(first_id.len(), 36); // RFC 4122 UUID v4

    let (cx, cy) = rt.find("wi-chain-prev-1").unwrap();
    rt.pointer_down(cx, cy);
    rt.pointer_up(cx, cy);
    rt.frame(1.0 / 60.0);

    let proj = &rt.state.active_project.as_ref().unwrap().project;
    assert_eq!(proj.work_items[1].inputs.len(), 1);
    assert_eq!(
        proj.work_items[1].inputs[0],
        WorkInput::WorkItemOutput {
            work_item_id: first_id.clone(),
            role: InputRole::FirstFrame,
        }
    );

    // Tuning is disabled until a cached model is selected on the first work item.
    rt.click("tree-wi-0-config");
    assert_ne!(
        rt.state.tree_selection,
        TreeSelection::WorkItemConfig(first_id.clone()),
        "Tuning must remain disabled until a model is selected"
    );

    // Select a cached model from the work item's first-field Model dropdown (no warning on first select).
    rt.click("dd-wi-model-0");
    rt.click("dd-opt-wi-model-0-0");
    assert!(rt.find("model-change-confirm-modal").is_none());
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0].model_id,
        "black-forest-labs/FLUX.2-klein-9b-kv"
    );

    // Edit prompt in bottom editor and apply.
    let (px, py) = rt.find("tree-wi-0-prompt").unwrap();
    rt.pointer_down(px, py);
    rt.pointer_up(px, py);
    rt.frame(1.0 / 60.0);
    assert_eq!(
        rt.state.tree_selection,
        TreeSelection::WorkItemPrompt(first_id),
        "clicking tree-wi-0-prompt at ({px},{py}) should select first work item prompt, presented={:?}, tree={:?}",
        rt.presented("tree-wi-0-prompt"),
        rt.presented("workspace-tree"),
    );
    rt.state.editor_text = TextEdit::new("Custom studio lighting prompt");
    // Clicking away to Tuning autosaves the edited prompt automatically (#7, #18).
    rt.click("tree-wi-0-config");
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0].prompt,
        "Custom studio lighting prompt",
    );

    // Verify Simple Tuning controls actually update and persist values (#2, #3, #4).
    rt.click("wi-aspect-16x9");
    let wi0 = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
    assert_eq!((wi0.tuning.width, wi0.tuning.height), (1280, 720));
    assert_eq!(rt.state.simple_tuning.width.text, "1280");
    assert_eq!(rt.state.simple_tuning.height.text, "720");

    // Verify XL and Max size presets on FLUX.2-klein-9b-kv (4 MP ceiling) and aspect switch preservation.
    rt.click("wi-size-xlarge");
    let wi0 = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
    assert_eq!((wi0.tuning.width, wi0.tuning.height), (2048, 1152));
    rt.click("wi-size-max");
    let wi0 = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
    assert_eq!((wi0.tuning.width, wi0.tuning.height), (2560, 1440));
    rt.click("wi-aspect-9x16");
    let wi0 = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
    assert_eq!((wi0.tuning.width, wi0.tuning.height), (1440, 2560));

    let seed_before = wi0.tuning.seed;
    rt.click("wi-seed-refresh");
    let seed_after = rt.state.active_project.as_ref().unwrap().project.work_items[0]
        .tuning
        .seed;
    assert_ne!(seed_after, seed_before);
    assert_eq!(rt.state.simple_tuning.seed.text, seed_after.to_string());
}

#[test]
fn apply_config_events_updates_state_and_status() {
    let mut s = State::default();
    let loaded = AppConfig {
        dark_mode: false,
        ..AppConfig::default()
    };
    assert!(s.apply_event(AppEvent::ConfigLoaded(Ok(loaded))));
    assert!(!s.config.dark_mode);
    assert_eq!(s.status_text, "Ready");

    s.status_text = "Theme: Light".to_owned();
    assert!(s.apply_event(AppEvent::ConfigSaved(Ok(()))));
    assert_eq!(s.status_text, "Settings saved");

    assert!(s.apply_event(AppEvent::ConfigSaved(Err("disk full".to_owned()))));
    assert!(s.status_text.contains("disk full"));
}

#[test]
fn simple_advanced_modes_model_specific_fields_tooltips_rename_and_reports_work() {
    let mut proj = Project::new("Studio");
    let flux_item = WorkItem::new_image("img-001", "Flux Shot");
    let wan_item = WorkItem::new_video("vid-001", "Wan Clip");
    let mut qwen_item = WorkItem::new_image("img-002", "Qwen Edit");
    qwen_item.adapter = ModelAdapter::QwenImageEdit;
    qwen_item.model_id = "unsloth/Qwen-Image-Edit-2511-GGUF".to_owned();
    proj.work_items = vec![flux_item, wan_item, qwen_item];

    let mut init_state = State::default();
    assert!(
        init_state.apply_event(AppEvent::ProjectOpened(Ok(ProjectHandle {
            root: PathBuf::from("/tmp/studio"),
            project: proj,
        })))
    );
    let env = Env {
        system_dark: true,
        scale: 2.0,
    };
    let mut rt = Runtime::new(init_state, view, (1120.0, 920.0), env);
    // FLUX.2-klein must NOT show Negative Prompt in the tree; Wan 2.2 and Qwen-Image-Edit MUST.
    // img-001 starts expanded from ProjectOpened.
    rt.frame(1.0 / 60.0);
    assert!(rt.find("tree-wi-0-neg").is_none());

    // Collapse img-001 and expand vid-001 via UI expand buttons.
    let (e0x, e0y) = rt.find("tree-wi-expand-0").unwrap();
    rt.pointer_down(e0x, e0y);
    rt.pointer_up(e0x, e0y);
    rt.frame(1.0 / 60.0);

    let (e1x, e1y) = rt.find("tree-wi-expand-1").unwrap();
    rt.pointer_down(e1x, e1y);
    rt.pointer_up(e1x, e1y);
    rt.frame(1.0 / 60.0);
    assert!(rt.find("tree-wi-1-neg").is_some());

    // Verify model-specific capability matrix directly.
    let flux_caps = ModelAdapter::Flux2KleinKv.capabilities("black-forest-labs/FLUX.2-klein-9b-kv");
    assert!(!flux_caps.uses_negative_prompt);
    assert!(!flux_caps.uses_video_timing);
    let wan_caps = ModelAdapter::Wan22.capabilities("Wan-AI/Wan2.2-I2V-A14B-Diffusers");
    assert!(wan_caps.uses_negative_prompt);
    assert!(wan_caps.uses_video_timing);
    assert!(wan_caps.uses_guidance_scale_2);
    let qwen_caps = ModelAdapter::QwenImageEdit.capabilities("unsloth/Qwen-Image-Edit-2511-GGUF");
    assert!(qwen_caps.uses_negative_prompt);
    assert!(qwen_caps.uses_true_cfg_scale);
    assert!(qwen_caps.uses_gguf_file);

    // Open Tuning for vid-001 via tree click -> defaults to Simple mode, locked to selected model.
    assert!(rt.find("dd-wi-model-1").is_some());
    rt.click("tree-wi-1-config");
    assert_eq!(rt.state.editor_config_mode, ConfigEditMode::Simple);
    assert!(rt.find("simple-tuning-config-vid-001").is_some());
    assert!(rt.find("dd-wi-model").is_none());
    assert!(rt.find("wi-model-locked").is_some());
    assert!(rt.find("wi-true-cfg").is_none());

    // Toggle Advanced mode -> raw JSON editor appears; toggle back -> Simple form appears.
    rt.click("editor-mode-advanced");
    assert_eq!(rt.state.editor_config_mode, ConfigEditMode::Advanced);
    assert!(rt.find("workspace-text-editor").is_some());

    rt.click("editor-mode-simple");
    assert_eq!(rt.state.editor_config_mode, ConfigEditMode::Simple);
    assert!(rt.find("simple-tuning-config-vid-001").is_some());

    // Collapse vid-001 and expand img-002 (Qwen-Image-Edit) -> Negative Prompt shown.
    rt.click("tree-wi-expand-1");
    rt.click("tree-wi-expand-2");
    assert!(rt.find("tree-wi-2-neg").is_some());

    // Rename work item cleanly.
    rt.state.begin_rename_work_item("img-001".to_owned());
    rt.state.rename_edit = TextEdit::new("Hero Portrait");
    rt.state.commit_rename_work_item();
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0].name,
        "Hero Portrait"
    );

    // Reference description + prompt expansion events sync into the client project
    // with matching source hashes so subsequent runs implicitly skip.
    {
        let wi0_mut = &mut rt.state.active_project.as_mut().unwrap().project.work_items[0];
        wi0_mut.expand_prompt = true;
        wi0_mut.inputs.push(project::WorkInput::AssetFile {
            path: "assets/ref.png".to_owned(),
            role: project::InputRole::Reference,
        });
    }
    let orig_prompt = rt.state.active_project.as_ref().unwrap().project.work_items[0]
        .prompt
        .clone();
    let proj_root = rt.state.active_project.as_ref().unwrap().root.clone();
    assert!(rt.state.apply_event(AppEvent::QueueEvent {
        project_root: proj_root.clone(),
        event: QueueRunEvent::ItemReferenceDescribed {
            work_item_id: "img-001".to_owned(),
            input_idx: 0,
            description: "Reference 1: studio subject".to_owned(),
            source_hash: Some("deadbeef12345678".to_owned()),
        },
    }));
    assert!(rt.state.apply_event(AppEvent::QueueEvent {
        project_root: proj_root.clone(),
        event: QueueRunEvent::ItemPromptExpanded {
            work_item_id: "img-001".to_owned(),
            expanded_prompt: "Expanded rich studio lighting portrait".to_owned(),
            expanded_negative_prompt: None,
        },
    }));
    let llm_model = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .system
        .local_llm
        .model_id
        .clone();
    let wi0 = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
    assert_eq!(wi0.prompt, orig_prompt);
    assert_eq!(wi0.input_description(0), "Reference 1: studio subject");
    assert!(!wi0.needs_reference_description(0, "deadbeef12345678"));
    assert_eq!(
        wi0.expanded_prompt.as_deref(),
        Some("Expanded rich studio lighting portrait")
    );
    assert!(!wi0.needs_prompt_expansion(&llm_model));

    // Failure event populates read-only ExecutionReport in Preview panel.
    let rep = ExecutionReport {
        work_item_id: "vid-001".to_owned(),
        work_item_name: "Wan Clip".to_owned(),
        stage: "Python Worker (wan22)".to_owned(),
        summary: "CUDA OOM".to_owned(),
        details: "Traceback: OOM".to_owned(),
        exit_code: Some(1),
    };
    assert!(rt.state.apply_event(AppEvent::QueueEvent {
        project_root: proj_root,
        event: QueueRunEvent::ItemFailed {
            work_item_id: "vid-001".to_owned(),
            message: "CUDA OOM".to_owned(),
            report: rep,
        },
    }));
    // Trigger UI click on the failed badge to open the read-only report in Preview.
    let (e2x, e2y) = rt.find("tree-wi-expand-2").unwrap();
    rt.pointer_down(e2x, e2y);
    rt.pointer_up(e2x, e2y);
    rt.frame(1.0 / 60.0);
    let (fx, fy) = rt.find("wi-failed-badge-1").unwrap();
    rt.pointer_down(fx, fy);
    rt.pointer_up(fx, fy);
    rt.frame(1.0 / 60.0);
    assert!(rt.find("preview-report-body").is_some());
    assert!(rt.find("preview-report-copy").is_some());

    // Settings drawer supports Simple <-> Advanced JSON toggle and Enable Tooltips toggle.
    let (mx, my) = rt.find("menu-settings").unwrap();
    rt.pointer_down(mx, my);
    rt.pointer_up(mx, my);
    for _ in 0..30 {
        rt.frame(1.0 / 60.0);
    }
    assert!(rt.state.config.enable_tooltips);
    assert!(rt.find("tooltips-switch").is_some());
    let (tx, ty) = rt.find("tooltips-switch").unwrap();
    rt.pointer_down(tx, ty);
    rt.pointer_up(tx, ty);
    rt.frame(1.0 / 60.0);
    assert!(!rt.state.config.enable_tooltips);

    let (sax, say) = rt.find("settings-mode-advanced").unwrap();
    rt.pointer_down(sax, say);
    rt.pointer_up(sax, say);
    rt.frame(1.0 / 60.0);
    assert!(rt.find("settings-json-editor").is_some());
}

#[test]
fn title_warnings_preflight_modal_adapter_hidden_and_knowledge_base_work() {
    let mut proj = Project::new("Preflight Demo");
    proj.system.offload_mode = OffloadMode::None;
    proj.work_items = vec![WorkItem::new_image("img-001", "Hero Portrait")];

    let mut init_state = State::default();
    init_state.apply_event(AppEvent::ProjectOpened(Ok(ProjectHandle {
        root: PathBuf::from("/tmp/preflight"),
        project: proj,
    })));
    // Simulate CPU-only hardware + missing torch dependency.
    init_state.apply_event(AppEvent::HardwareDetected(HardwareProfile::default()));
    init_state.apply_event(AppEvent::DepsChecked(DependencyReport {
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
    }));
    init_state.select_tree_node(TreeSelection::WorkItemConfig("img-001".to_owned()));

    let env = Env {
        system_dark: true,
        scale: 2.0,
    };
    let mut rt = Runtime::new(init_state, view, (1120.0, 720.0), env);
    rt.frame(1.0 / 60.0);

    // Title bar displays both hardware warning and missing-dependency warning pills.
    assert!(rt.find("title-hw-warning").is_some());
    assert!(rt.find("title-deps-warning").is_some());

    // Simple Tuning view is locked to the work item's selected model (no Model or Adapter dropdowns).
    assert!(rt.find("wi-model-locked").is_some());
    assert!(rt.find("dd-wi-model").is_none());
    assert!(rt.find("dd-wi-adapter").is_none());

    // Knowledge Base icon is pinned at the bottom of the left menu rail below HF.
    let (_, hf_y) = rt.find("menu-hf").unwrap();
    let (_, help_y) = rt.find("menu-help").unwrap();
    assert!(help_y > hf_y + 100.0);

    // Queue the work item with + then click Run Queue to trigger Preflight Warnings modal.
    rt.click("wi-enqueue-0");
    assert!(rt.find("queue-pending-item-0").is_some());
    rt.click("queue-run-btn");
    assert!(rt.find("preflight-modal").is_some());
    assert!(rt.find("preflight-install-deps").is_some());
    assert!(rt.find("preflight-run-anyway").is_some());

    // Dismiss preflight modal cleanly.
    rt.click("preflight-cancel");
    assert!(rt.find("preflight-modal").is_none());

    // Open Knowledge Base via bottom ? icon and follow a cross-article link.
    rt.click("menu-help");
    assert!(rt.find("help-drawer").is_some());
    assert!(rt.find("kb-search-input").is_some());
    assert!(rt.find("kb-toc-hardware").is_some());
    rt.click("kb-toc-hardware");
    assert_eq!(rt.state.kb_article_id, "hardware");
    assert!(rt.find("kb-article-hardware").is_some());
}

#[test]
fn references_dropdown_pending_preview_output_restore_clear_and_disk_sizes_work() {
    let mut proj = Project::new("Retain UI Test");
    let mut img = WorkItem::new_image("img-001", "Hero Portrait");
    img.prompt = "Golden hour portrait v1".to_owned();
    img.inputs.push(WorkInput::AssetFile {
        path: "assets/ref.png".to_owned(),
        role: InputRole::Reference,
    });
    let mut vid = WorkItem::new_video("vid-001", "Motion Clip");
    vid.inputs.push(WorkInput::WorkItemOutput {
        work_item_id: "img-001".to_owned(),
        role: InputRole::FirstFrame,
    });
    proj.work_items = vec![img.clone(), vid.clone()];
    let rec = proj.record_output("outputs/img-001.png".to_owned(), 2_048_000, img, Vec::new());

    let mut init_state = State::default();
    init_state.apply_event(AppEvent::ProjectOpened(Ok(ProjectHandle {
        root: PathBuf::from("/tmp/ligma-nonexistent-retain-ui"),
        project: proj,
    })));
    init_state.project_files = ProjectFilesSnapshot {
        prompts: Vec::new(),
        assets: vec!["assets/ref.png".to_owned()],
        outputs: vec!["outputs/img-001.png".to_owned()],
        file_sizes: BTreeMap::from([("assets/ref.png".to_owned(), 512_000)]),
        project_total_bytes: 2_560_000,
        prompts_bytes: 0,
        assets_bytes: 512_000,
        outputs_bytes: 2_048_000,
        work_item_bytes: BTreeMap::from([("img-001".to_owned(), 2_048_000)]),
        work_items_total_bytes: 2_560_000,
    };
    init_state.expanded_items.insert("img-001".to_owned());

    let env = Env {
        system_dark: true,
        scale: 2.0,
    };
    let mut rt = Runtime::new(init_state, view, (1120.0, 920.0), env);
    rt.frame(1.0 / 60.0);

    // Disk sizes appear in Workspace header, Work Items header, and Outputs header.
    assert!(rt.find("panel-meta-workspace").is_some());
    assert!(rt.find("tree-work-items-size").is_some());

    // Reference browse button and reference entry appear directly inside expanded work item.
    assert!(rt.find("tree-wi-0-add-ref").is_some());
    assert!(rt.find("tree-wi-0-ref-0").is_some());

    // Clicking an ungenerated upstream work item input shows friendly PendingUpstream preview (no error).
    rt.click("tree-wi-expand-0");
    rt.click("tree-wi-expand-1");
    rt.click("tree-wi-1-ref-0");
    assert!(rt.find("preview-pending-upstream").is_some());

    // Open output right-click menu -> Verify Show in File Browser, Export, and Restore options.
    rt.state.context_menu = Some(ContextMenuState {
        target: ContextMenuTarget::Output {
            rel_path: "outputs/img-001.png".to_owned(),
            output_record_id: Some(rec.id.clone()),
            source: crate::RenameOutputSource::OutputsList,
        },
        x: 200.0,
        y: 200.0,
    });
    rt.click("tree-wi-expand-1"); // collapse to trigger view rebuild cleanly
    rt.state.context_menu = Some(ContextMenuState {
        target: ContextMenuTarget::Output {
            rel_path: "outputs/img-001.png".to_owned(),
            output_record_id: Some(rec.id.clone()),
            source: crate::RenameOutputSource::OutputsList,
        },
        x: 200.0,
        y: 200.0,
    });
    // Trigger restore directly through State and confirm a new restored work item is added.
    let before = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .len();
    // Standalone output (no upstream work-item chain) restores immediately without a dialog.
    rt.state.restore_work_item_from_output(rec.id.clone());
    assert!(rt.state.restore_output_modal.is_none());
    let after = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .len();
    assert_eq!(after, before + 1);

    // Chained output (relies on an upstream work item) DOES present the restore mode dialog.
    let chained_rec = {
        let proj = &mut rt.state.active_project.as_mut().unwrap().project;
        let up_snap = proj.work_items[0].clone();
        let mut child_snap = WorkItem::new_video("vid-chain-snap", "Chained Clip");
        child_snap.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: up_snap.id.clone(),
            role: InputRole::FirstFrame,
        });
        proj.record_output(
            "outputs/vid-chain-snap.mp4".to_owned(),
            1024,
            child_snap,
            vec![up_snap],
        )
    };
    rt.state
        .restore_work_item_from_output(chained_rec.id.clone());
    assert!(rt.state.restore_output_modal.is_some());
    rt.state.restore_output_modal = None;
    // Collapse expanded items so the OUTPUTS section is visible without scrolling.
    rt.state.expanded_items.clear();
    rt.state.work_items_collapsed = true;
    rt.click("tree-system-config");

    // Clicking Clear button on OUTPUTS opens confirmation modal; Cancel dismisses it.
    rt.click("outputs-clear-btn");
    assert!(rt.find("clear-outputs-modal").is_some());
    assert!(rt.find("clear-outputs-confirm").is_some());
    rt.click("clear-outputs-cancel");
    assert!(rt.find("clear-outputs-modal").is_none());

    // Projects drawer places New Project + Import Bundle in the top row and keeps only
    // Export Bundle inside the Active Project card (no Open Folder or Save button).
    rt.click("menu-projects");
    assert!(rt.find("active-project-size").is_some());
    assert!(rt.find("project-open-browse-btn").is_none());
    assert!(rt.find("project-save-btn").is_none());
    let (new_r, _) = rt.presented("project-new-modal-btn").unwrap();
    let (imp_r, _) = rt.presented("project-import-bundle-btn").unwrap();
    let (exp_r, _) = rt.presented("project-export-bundle-btn").unwrap();
    let (active_r, _) = rt.presented("active-project-card").unwrap();
    assert!(
        (imp_r[1] - new_r[1]).abs() <= 2.0,
        "Import Bundle should sit in the same top row beside New Project"
    );
    assert!(
        imp_r[1] + imp_r[3] <= active_r[1],
        "Import Bundle should sit above the Active Project card"
    );
    assert!(
        exp_r[1] >= active_r[1] && exp_r[1] + exp_r[3] <= active_r[1] + active_r[3] + 1.0,
        "Export Bundle should live inside the Active Project card"
    );
}

#[test]
fn remote_server_target_overrides_local_warnings_models_and_shows_working_queue() {
    let mut proj = Project::new("Laptop Project");
    proj.work_items = vec![WorkItem::new_image("img-001", "Hero Portrait")];

    let mut init_state = State::default();
    init_state.apply_event(AppEvent::ProjectOpened(Ok(ProjectHandle {
        root: PathBuf::from("/tmp/ligma-laptop-ui"),
        project: proj,
    })));
    // Simulate laptop with NO GPU and missing local PyTorch.
    init_state.apply_event(AppEvent::HardwareDetected(HardwareProfile::default()));
    init_state.apply_event(AppEvent::DepsChecked(DependencyReport {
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
    }));

    // Register a connected desktop GPU server with RTX 3080 Ti and installed deps/models.
    let desktop_hw =
        hardware::parse_nvidia_smi_csv("NVIDIA GeForce RTX 3080 Ti, 12288, 8.6", 65_536).unwrap();
    let desktop_info = ServerInfo {
        server_id: "srv-desktop".to_owned(),
        server_name: "Desktop RTX".to_owned(),
        hostname: "arch-desktop".to_owned(),
        app_version: "0.1.0".to_owned(),
        port: 47820,
        hardware: desktop_hw.clone(),
        deps: DependencyReport {
            checked: true,
            venv_exists: true,
            python_bin_used: ".venv/bin/python".to_owned(),
            items: vec![
                deps::DependencyItem {
                    id: std::borrow::Cow::Borrowed("torch"),
                    name: std::borrow::Cow::Borrowed("PyTorch (torch)"),
                    required: true,
                    installed: true,
                    detail: "2.6.0 (cuda)".to_owned(),
                    tooltip: std::borrow::Cow::Borrowed("PyTorch"),
                    update_available: None,
                },
                deps::DependencyItem {
                    id: std::borrow::Cow::Borrowed("diffusers"),
                    name: std::borrow::Cow::Borrowed("Diffusers"),
                    required: true,
                    installed: true,
                    detail: "0.33.0".to_owned(),
                    tooltip: std::borrow::Cow::Borrowed("Diffusers"),
                    update_available: None,
                },
            ],
        },
        cached_models: vec![CachedModel {
            repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
            category: ModelCategory::ImageGeneration,
            size_bytes: 18_000_000_000,
            snapshot_count: 1,
            path: PathBuf::new(),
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
        }],
        queue: Vec::new(),
    };
    init_state.apply_event(AppEvent::RemoteServerProbed {
        remembered_id: None,
        host: "192.168.1.42".to_owned(),
        port: 47820,
        auth_token: None,
        save_remembered: true,
        silent: false,
        result: Ok(desktop_info),
    });
    init_state.select_tree_node(TreeSelection::SystemConfig);

    let env = Env {
        system_dark: true,
        scale: 2.0,
    };
    let mut rt = Runtime::new(init_state, view, (1120.0, 720.0), env);
    rt.frame(1.0 / 60.0);

    // Targeting Local Machine: laptop shows both local No GPU & Missing PyTorch warnings.
    assert!(rt.find("title-hw-warning").is_some());
    assert!(rt.find("title-deps-warning").is_some());
    assert!(rt.find("title-remote-target-badge").is_none());

    // Switch Execution Target in System Config dropdown to "Desktop RTX (Online)".
    rt.click("dd-sys-exec-target");
    rt.click("dd-opt-sys-exec-target-1");
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .system
            .execution_server_id
            .as_deref(),
        Some("srv-desktop")
    );

    // Local laptop warnings disappear, replaced by Server: Desktop RTX badge,
    // and effective cached models now reflect the desktop server's FLUX.2 model!
    assert!(rt.find("title-hw-warning").is_none());
    assert!(rt.find("title-deps-warning").is_none());
    assert!(rt.find("title-remote-target-badge").is_some());
    assert_eq!(rt.state.effective_cached_models().len(), 1);
    assert_eq!(
        rt.state.effective_cached_models()[0].repo_id,
        "black-forest-labs/FLUX.2-klein-9b-kv"
    );

    // Verify visual Working Queue displays both local and remote jobs clearly.
    rt.state
        .apply_event(AppEvent::QueueCoordinatorUpdated(vec![QueuedJobSummary {
            job_id: "remote-0001".to_owned(),
            owner: network::JobOwner::Remote {
                client_name: "studio-laptop".to_owned(),
                client_addr: "192.168.1.77".to_owned(),
            },
            project_name: "Laptop Project".to_owned(),
            phase: JobPhase::Running,
            total_items: 1,
            completed_items: 0,
            failed_items: 0,
            active_item_name: Some("Hero Portrait".to_owned()),
            active_message: "Denoising".to_owned(),
            active_step: 2,
            active_total: 8,
            items: Vec::new(),
        }]));
    rt.click("menu-settings");
    assert!(rt.find("working-queue-bar").is_some());
    assert!(rt.find("queue-active-item-0").is_some());
    assert!(rt.find("queue-active-cancel-0").is_some());

    // Settings drawer shows Client / Server Networking controls & remembered server.
    assert!(rt.find("settings-server-card").is_some());
    assert!(rt.find("server-mode-switch").is_some());
    assert!(rt.find("server-init-lan-btn").is_some());
    assert!(rt.find("lan-scan-btn").is_some());
    assert!(rt.find("remembered-server-0").is_some());
}

#[test]
fn uuid_provenance_output_rename_drag_drop_and_preview_lru_work() {
    let dir = std::env::temp_dir().join(format!("ligma-plan-features-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut handle = Project::create(&dir, "Studio Provenance".to_owned()).unwrap();

    let id1 = handle.project.next_work_item_id("img");
    let id2 = handle.project.next_work_item_id("vid");
    assert_ne!(id1, id2);
    assert_eq!(id1.len(), 36);

    let mut wi1 = WorkItem::new_image(id1.clone(), "Hero Portrait");
    assert_eq!(wi1.output_path, "outputs/hero-portrait.png");
    wi1.prompt = "Golden hour editorial portrait".to_owned();

    let wi2 = WorkItem::new_video(id2.clone(), "Slow Zoom");
    assert_eq!(wi2.output_path, "outputs/slow-zoom.mp4");

    std::fs::write(dir.join(&wi1.output_path), b"PNG-MOCK-BYTES").unwrap();
    let rec = handle
        .project
        .record_output(wi1.output_path.clone(), 14, wi1.clone(), Vec::new());
    assert_eq!(rec.id.len(), 36);
    assert!(rec.system_snapshot.is_some());
    handle.project.work_items = vec![wi1, wi2];

    let mut state = State {
        active_project: Some(handle),
        ..State::default()
    };

    // 1. Drag output of an active prior work item onto Video work item -> auto-links WorkItemOutput (same as +In)!
    state.attach_dropped_item_to_work_item(
        &id2,
        &LigmaDragItem::Output {
            output_id: Some(rec.id.clone()),
            rel_path: "outputs/hero-portrait.png".to_owned(),
        },
    );
    assert_eq!(
        state.active_project.as_ref().unwrap().project.work_items[1].inputs,
        vec![WorkInput::WorkItemOutput {
            work_item_id: id1.clone(),
            role: InputRole::FirstFrame,
        }]
    );

    // Deleting an UNGENERATED upstream work item with a dependent opens cascade confirmation modal!
    let ungen_id = state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .next_work_item_id("img");
    let ungen_wi = WorkItem::new_image(ungen_id.clone(), "Ungenerated Draft");
    let mut ungen_dep = WorkItem::new_video(
        state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .next_work_item_id("vid"),
        "Draft Zoom",
    );
    ungen_dep.inputs.push(WorkInput::WorkItemOutput {
        work_item_id: ungen_id.clone(),
        role: InputRole::FirstFrame,
    });
    {
        let proj_mut = &mut state.active_project.as_mut().unwrap().project;
        proj_mut.work_items.push(ungen_wi);
        proj_mut.work_items.push(ungen_dep);
    }
    state.delete_work_item(2);
    assert!(state.delete_work_item_confirm.is_some());
    state.confirm_delete_work_item_cascade();
    assert_eq!(
        state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .len(),
        2
    );

    // 2. Rename output display name cleanly (keeps stable file on disk & OutputRef linked!).
    state.begin_rename_output("outputs/hero-portrait.png".to_owned());
    state.rename_edit = TextEdit::new("Golden Final");
    state.commit_rename_output();

    assert!(dir.join("outputs/hero-portrait.png").is_file());
    let proj = &state.active_project.as_ref().unwrap().project;
    assert_eq!(
        proj.output_record_by_id(&rec.id).unwrap().display_name,
        "Golden Final"
    );
    assert_eq!(
        proj.output_record_by_id(&rec.id).unwrap().path,
        "outputs/hero-portrait.png"
    );
    let plan = queue::plan_execution_with_history(
        &proj.work_items,
        &proj.output_history,
        std::slice::from_ref(&id2),
        true,
    )
    .unwrap();
    assert_eq!(plan.len(), 2);
    assert_eq!(plan[1].resolved_inputs[0].path, "outputs/hero-portrait.png");

    // 2b. Low-level disk rename helper still keeps OutputRef linked and rejects traversal.
    state
        .active_project
        .as_mut()
        .unwrap()
        .project
        .rename_output_file(&dir, "outputs/hero-portrait.png", "golden_final")
        .unwrap();
    assert!(!dir.join("outputs/hero-portrait.png").exists());
    assert!(dir.join("outputs/golden_final.png").is_file());
    let proj = &state.active_project.as_ref().unwrap().project;
    assert_eq!(
        proj.output_record_by_id(&rec.id).unwrap().path,
        "outputs/golden_final.png"
    );

    // 3. Standalone work item restores immediately from its immutable provenance bundle (no dialog).
    let before_count = state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .len();
    state.restore_work_item_from_output(rec.id.clone());
    assert!(state.restore_output_modal.is_none());
    let proj = &state.active_project.as_ref().unwrap().project;
    assert_eq!(proj.work_items.len(), before_count + 1);
    let restored = proj.work_items.last().unwrap();
    assert_ne!(restored.id, id1);
    assert_eq!(restored.id.len(), 36);
    assert_eq!(restored.prompt, "Golden hour editorial portrait");

    // 4. Reject invalid rename attempts cleanly.
    assert!(
        state
            .active_project
            .as_mut()
            .unwrap()
            .project
            .rename_output_file(&dir, "outputs/golden_final.png", "../escape.png")
            .is_err()
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn client_remote_queue_card_and_fixed_width_resource_meters_work() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use crate::hardware::SystemUsageSnapshot;
    use crate::network::JobOwner;

    let env = Env {
        system_dark: true,
        scale: 2.0,
    };

    let mut init_state = State::default();
    let mut proj = Project::new("Long Video");
    proj.work_items
        .push(WorkItem::new_video("vid-1", "Wan 2.2 Video"));
    init_state.active_project = Some(ProjectHandle {
        root: PathBuf::from("/tmp/ligma-test-remote-ui"),
        project: proj,
    });
    let cancel_flag = Arc::new(AtomicBool::new(false));
    init_state.queue_running = true;
    init_state.queue_cancel = Some(Arc::clone(&cancel_flag));
    init_state.remote_queue.push(QueuedJobSummary {
        job_id: "remote-0001".to_owned(),
        owner: JobOwner::Remote {
            client_name: "archdesktop".to_owned(),
            client_addr: "192.168.1.173:47820".to_owned(),
        },
        project_name: "Long Video".to_owned(),
        phase: JobPhase::Running,
        total_items: 2,
        completed_items: 1,
        failed_items: 0,
        active_item_name: Some("Wan 2.2 Video".to_owned()),
        active_message: "Wan 2.2 step 4/30".to_owned(),
        active_step: 4,
        active_total: 30,
        items: vec![network::QueuedJobItemSummary {
            item_id: "vid-1".to_owned(),
            source_work_item_id: Some("vid-1".to_owned()),
            is_variation: false,
            name: "Wan 2.2 Video".to_owned(),
            kind_badge: "VID".to_owned(),
            subtitle: "Wan2.2-TI2V-5B · seed 42".to_owned(),
            state: crate::queue::WorkItemRunState::Running {
                step: 4,
                total: 30,
                message: "Wan 2.2 step 4/30".to_owned(),
            },
            output_path: None,
            elapsed_ms: None,
            finish_seq: 0,
            dismissed: false,
        }],
    });
    init_state.system_usage = SystemUsageSnapshot {
        sampled: true,
        cpu_pct: 9.0,
        ram_used_mb: 8_192,
        ram_total_mb: 65_536,
        gpu_util_pct: Some(8.0),
        vram_used_mb: Some(1_024),
        vram_total_mb: Some(12_288),
    };

    let mut rt = Runtime::new(init_state, view, (1120.0, 720.0), env);
    rt.frame(0.0);

    // 1. Client-side remote job item and cancel button must be present.
    assert!(rt.find("queue-active-item-0").is_some());
    assert!(rt.find("queue-active-cancel-0").is_some());

    // Record resource meter centers at low digit counts (9%, 8.0/64G, 8%, 1.0/12G).
    let cpu_before = rt.find("res-cpu").expect("res-cpu pill");
    let ram_before = rt.find("res-ram").expect("res-ram pill");
    let gpu_before = rt.find("res-gpu").expect("res-gpu pill");
    let vram_before = rt.find("res-vram").expect("res-vram pill");

    // 2. Update values to max-width digit counts (100%, 63.9/64G, 100%, 11.9/12G) + progress event.
    rt.state.system_usage = SystemUsageSnapshot {
        sampled: true,
        cpu_pct: 100.0,
        ram_used_mb: 65_433,
        ram_total_mb: 65_536,
        gpu_util_pct: Some(100.0),
        vram_used_mb: Some(12_185),
        vram_total_mb: Some(12_288),
    };
    let remote_root = rt
        .state
        .active_project
        .as_ref()
        .map(|h| h.root.clone())
        .unwrap_or_default();
    rt.state.apply_event(AppEvent::QueueEvent {
        project_root: remote_root,
        event: QueueRunEvent::ItemProgress {
            work_item_id: "vid-1".to_owned(),
            step: 15,
            total: 30,
            message: "Wan 2.2 step 15/30".to_owned(),
        },
    });
    rt.frame(0.016);

    assert_eq!(rt.state.remote_queue[0].active_step, 15);
    assert_eq!(rt.state.remote_queue[0].active_total, 30);

    // Resource meter positions must NOT shift horizontally when digits change width!
    let cpu_after = rt.find("res-cpu").unwrap();
    let ram_after = rt.find("res-ram").unwrap();
    let gpu_after = rt.find("res-gpu").unwrap();
    let vram_after = rt.find("res-vram").unwrap();
    assert!((cpu_before.0 - cpu_after.0).abs() < 0.5);
    assert!((ram_before.0 - ram_after.0).abs() < 0.5);
    assert!((gpu_before.0 - gpu_after.0).abs() < 0.5);
    assert!((vram_before.0 - vram_after.0).abs() < 0.5);

    // 3. Clicking Cancel on the active remote item cancels the remote job!
    let (cx, cy) = rt.find("queue-active-cancel-0").unwrap();
    rt.pointer_down(cx, cy);
    rt.pointer_up(cx, cy);
    rt.frame(0.032);
    assert!(cancel_flag.load(Ordering::Relaxed));
    assert_eq!(rt.state.remote_queue[0].phase, JobPhase::Cancelled);
}

#[test]
fn hf_suggested_models_defaults_to_none_and_expands_for_hardware_tier() {
    use crate::hardware::{GpuBackend, HardwareProfile, HardwareTier};
    use crate::hf::suggested::SuggestedTierFilter;

    let env = Env {
        system_dark: true,
        scale: 2.0,
    };

    let init_state = State {
        active_menu: Some(MenuTab::HuggingFace),
        hardware: Some(HardwareProfile {
            backend: GpuBackend::Cuda,
            gpu_name: Some("NVIDIA GeForce RTX 3080 Ti".to_owned()),
            vram_mb: 12_288,
            system_ram_mb: 65_536,
            compute_cap: Some((8, 6)),
            supports_bf16: true,
            supports_fp8: false,
            unified_memory: false,
            tier: HardwareTier::MidVram,
        }),
        ..State::default()
    };

    let mut rt = Runtime::new(init_state, view, (1120.0, 720.0), env);
    rt.frame(0.0);

    // Suggested section sits between Search & Download and Downloaded Models.
    let search_y = rt.find("hf-search-section").expect("hf-search-section").1;
    let suggested_y = rt
        .find("hf-suggested-section")
        .expect("hf-suggested-section")
        .1;
    let cache_y = rt.find("hf-cache-section").expect("hf-cache-section").1;
    assert!(search_y < suggested_y && suggested_y < cache_y);

    // Default filter is None, so no suggested model cards are shown.
    assert_eq!(rt.state.hf_suggested_filter, SuggestedTierFilter::None);
    assert!(rt.find("hf-suggested-list").is_none());

    // Clicking Auto expands open-weight image + text models for the detected MidVram tier.
    let (ax, ay) = rt.find("hf-suggested-auto").expect("hf-suggested-auto");
    rt.pointer_down(ax, ay);
    rt.pointer_up(ax, ay);
    rt.frame(0.016);

    assert_eq!(rt.state.hf_suggested_filter, SuggestedTierFilter::Auto);
    assert!(rt.find("hf-suggested-list").is_some());
    assert!(rt.find("hf-suggested-item-0").is_some());
    assert!(rt.find("hf-suggested-item-1").is_some());
    assert!(rt.find("hf-suggested-toggle-0").is_some());

    // Clicking None collapses the list again.
    let (nx, ny) = rt.find("hf-suggested-none").expect("hf-suggested-none");
    rt.pointer_down(nx, ny);
    rt.pointer_up(nx, ny);
    rt.frame(0.032);

    assert_eq!(rt.state.hf_suggested_filter, SuggestedTierFilter::None);
    assert!(rt.find("hf-suggested-list").is_none());
}

#[test]
fn help_drawer_renders_markdown_without_raw_delimiters() {
    let env = Env {
        system_dark: true,
        scale: 2.0,
    };

    let init_state = State {
        active_menu: Some(MenuTab::Help),
        kb_article_id: "local-llm".to_owned(),
        ..State::default()
    };

    let mut rt = Runtime::new(init_state, view, (1120.0, 720.0), env);
    rt.frame(0.0);

    let a11y = rt.accessibility_json().to_string();
    assert!(a11y.contains("Expand Now"));
    assert!(!a11y.contains("**Expand Now**"));
    assert!(!a11y.contains("`llama-server`"));
}

#[test]
fn video_audio_section_is_collapsible_ordered_and_hides_video_inferred_controls() {
    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let mut proj = Project::new("Audio UX Test");
    proj.work_items
        .push(WorkItem::new_video("vid-1", "Hearth Clip"));
    let mut init_state = State {
        active_project: Some(ProjectHandle {
            root: PathBuf::from("/workspace/audio-ux"),
            project: proj,
        }),
        ..State::default()
    };
    init_state.expanded_items.insert("vid-1".to_owned());
    init_state.workspace_editor_split_frac = 0.62;

    let mut rt = Runtime::new(init_state, view, (1280.0, 1400.0), env);
    rt.frame(0.0);

    // Audio header sits strictly below References and strictly above Output.
    let refs_pos = rt.find("tree-wi-0-refs-header").expect("refs header");
    let audio_pos = rt.find("tree-wi-0-audio-header").expect("audio header");
    let out_pos = rt.find("tree-wi-0-output").expect("output row");
    assert!(
        audio_pos.1 > refs_pos.1,
        "Audio row must sit below References"
    );
    assert!(out_pos.1 > audio_pos.1, "Output row must sit below Audio");
    assert!(
        rt.find("tree-wi-0-audio-prompt").is_none(),
        "Audio starts collapsed"
    );

    // Enabling Audio switch turns audio on and auto-expands the Audio tree children.
    let sw = rt
        .find("tree-wi-0-audio-enable")
        .expect("audio enable switch");
    rt.pointer_down(sw.0, sw.1);
    rt.pointer_up(sw.0, sw.1);
    rt.frame(0.016);
    assert!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .audio
            .enabled
    );
    assert!(rt.find("tree-wi-0-audio-prompt").is_some());
    assert!(rt.find("tree-wi-0-audio-neg").is_some());
    assert!(rt.find("tree-wi-0-audio-expand-toggle").is_some());
    // Without Local LLM configured, Expanded Prompt / Expanded Negative Prompt stay collapsed underneath Prompt Expansion.
    assert!(rt.find("tree-wi-0-audio-expanded").is_none());
    assert!(rt.find("tree-wi-0-audio-expanded-neg").is_none());
    assert!(rt.find("tree-wi-0-audio-config").is_some());
    assert!(rt.find("tree-wi-0-audio-refs-header").is_some());

    // Clicking Audio Tuning opens Simple Audio Tuning without video-inferred fps/frames/width controls.
    let cfg_btn = rt.find("tree-wi-0-audio-config").expect("audio tuning row");
    rt.pointer_down(cfg_btn.0, cfg_btn.1);
    rt.pointer_up(cfg_btn.0, cfg_btn.1);
    rt.frame(0.016);
    assert!(rt.find("simple-audio-tuning-config-vid-1").is_some());
    assert!(rt.find("wi-audio-enabled").is_none());
    assert!(rt.find("wi-audio-inferred-summary").is_some());
    assert!(rt.find("wi-audio-seed").is_some());
    assert!(rt.find("wi-fps").is_none());
    assert!(rt.find("wi-frames").is_none());
    assert!(rt.find("wi-width").is_none());

    // Switching to Advanced JSON shows the serialized Audio Tuning JSON patch.
    let adv_btn = rt
        .find("editor-mode-advanced")
        .expect("advanced mode toggle");
    rt.pointer_down(adv_btn.0, adv_btn.1);
    rt.pointer_up(adv_btn.0, adv_btn.1);
    rt.frame(0.016);
    assert!(rt.state.editor_text.text.contains("\"enabled\": true"));
    assert!(rt.state.editor_text.text.contains("\"mix_mode\""));
}

#[test]
fn native_video_and_audio_preview_transport_controls_work() {
    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let mut proj = Project::new("Media Preview Test");
    proj.work_items
        .push(WorkItem::new_video("vid-1", "Hearth Clip"));
    let mut init_state = State {
        active_project: Some(ProjectHandle {
            root: PathBuf::from("/workspace/media-preview"),
            project: proj,
        }),
        ..State::default()
    };
    init_state.preview = crate::workspace::PreviewContent::Video {
        rel_path: "outputs/hearth_clip.mp4".to_owned(),
        bytes_len: 3_400_000,
    };

    let mut rt = Runtime::new(init_state, view, (1280.0, 900.0), env);
    rt.frame(0.0);

    // Without an active native video player (fallback card), hide the non-functional transport bar
    // and present the Open in System Player action cleanly.
    assert!(rt.find("preview-open-system-player-btn").is_some());
    assert!(rt.find("preview-video-controls").is_none());

    // Standalone audio preview shows the audio player card + working transport controls.
    let mut audio_state = State {
        active_project: rt.state.active_project.clone(),
        ..State::default()
    };
    audio_state.preview = crate::workspace::PreviewContent::Audio {
        rel_path: "assets/campfire_bed.wav".to_owned(),
        bytes_len: 1_250_000,
    };
    let mut rt_audio = Runtime::new(audio_state, view, (1280.0, 900.0), env);
    rt_audio.frame(0.0);
    assert!(rt_audio.find("preview-audio-body").is_some());
    assert!(rt_audio.find("preview-video-controls").is_some());
    assert!(rt_audio.find("preview-video-scrub").is_some());
    assert!(rt_audio.find("preview-video-play-btn").is_some());
    assert!(rt_audio.find("preview-video-loop-btn").is_some());
    assert!(rt_audio.find("preview-video-mute-btn").is_some());
    assert!(rt_audio.find("preview-video-volume").is_some());

    // Loop defaults to true and toggles cleanly via the Loop button.
    assert!(rt_audio.state.config.preview_video_loop);
    rt_audio.click("preview-video-loop-btn");
    assert!(!rt_audio.state.config.preview_video_loop);
    rt_audio.click("preview-video-loop-btn");
    assert!(rt_audio.state.config.preview_video_loop);

    // Mute toggles and remembers previous non-zero volume; setting volume unmutes automatically.
    assert!(!rt_audio.state.config.preview_audio_muted);
    assert_eq!(rt_audio.state.config.preview_audio_volume_pct, 100);
    rt_audio.state.set_media_volume_pct(42);
    rt_audio.frame(0.016);
    assert_eq!(rt_audio.state.config.preview_audio_volume_pct, 42);
    assert!(!rt_audio.state.config.preview_audio_muted);

    rt_audio.click("preview-video-mute-btn");
    assert!(rt_audio.state.config.preview_audio_muted);
    rt_audio.click("preview-video-mute-btn");
    assert!(!rt_audio.state.config.preview_audio_muted);
    assert_eq!(rt_audio.state.config.preview_audio_volume_pct, 42);

    rt_audio.state.set_media_volume_pct(0);
    assert!(rt_audio.state.config.preview_audio_muted);
    rt_audio.click("preview-video-mute-btn");
    assert!(!rt_audio.state.config.preview_audio_muted);
    assert_eq!(rt_audio.state.config.preview_audio_volume_pct, 42);
}

#[test]
fn select_model_resets_parameters_and_snaps_grids() {
    let mut img = WorkItem::new_image("img-1", "Shot 1");
    img.adapter = project::ModelAdapter::Ideogram46;
    img.model_id = "ideogram-ai/Ideogram-4.6-dev".to_owned();
    img.prompt_format = project::PromptFormat::IdeogramJson;
    img.tuning.width = 1000;
    img.tuning.height = 1000;
    img.tuning.guidance_scale = Some(4.5);
    img.expanded_prompt = Some("stale".to_owned());

    img.select_model("black-forest-labs/FLUX.1-schnell".to_owned(), None);
    assert_eq!(img.adapter, project::ModelAdapter::Flux1);
    assert_eq!(img.tuning.steps, 4);
    assert_eq!(img.tuning.width % 16, 0);
    assert_eq!(img.tuning.height % 16, 0);
    assert_eq!(img.tuning.guidance_scale, None);
    assert_eq!(img.prompt_format, project::PromptFormat::Plain);
    assert!(img.expanded_prompt.is_none());

    let mut vid = WorkItem::new_video("vid-1", "Clip 1");
    vid.select_model("MiniMaxAI/MiniMax-H3".to_owned(), None);
    assert_eq!(vid.adapter, project::ModelAdapter::MiniMaxH3);
    assert_eq!(vid.tuning.num_frames, Some(124));
    assert_eq!(vid.tuning.fps, Some(24));
    assert_eq!(vid.tuning.width % 32, 0);
    assert_eq!(vid.tuning.height % 32, 0);
}

#[test]
fn project_switch_isolates_background_queue_events() {
    let mut proj_a = Project::new("Project A");
    proj_a
        .work_items
        .push(WorkItem::new_image("img-1", "Shot A"));
    let mut proj_b = Project::new("Project B");
    proj_b
        .work_items
        .push(WorkItem::new_image("img-1", "Shot B"));

    let mut state = State {
        active_project: Some(ProjectHandle {
            root: PathBuf::from("/workspace/project-b"),
            project: proj_b,
        }),
        queue_running: true,
        ..State::default()
    };

    // Event from Project A must NOT mutate Project B's work item!
    state.apply_event(AppEvent::QueueEvent {
        project_root: PathBuf::from("/workspace/project-a"),
        event: QueueRunEvent::ItemPromptExpanded {
            work_item_id: "img-1".to_owned(),
            expanded_prompt: "LEAKED FROM A".to_owned(),
            expanded_negative_prompt: None,
        },
    });
    assert!(
        state.active_project.as_ref().unwrap().project.work_items[0]
            .expanded_prompt
            .is_none()
    );
    // QueueFinished from Project A still clears global queue_running cleanly.
    state.apply_event(AppEvent::QueueEvent {
        project_root: PathBuf::from("/workspace/project-a"),
        event: QueueRunEvent::QueueFinished {
            completed: 1,
            failed: 0,
        },
    });
    assert!(!state.queue_running);
}

#[test]
fn hf_supported_only_toggle_and_unsupported_cache_rows_work() {
    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let init_state = State {
        active_menu: Some(MenuTab::HuggingFace),
        hf_search_input: TextEdit::new("whisper"),
        hf_search_results: vec![HubModelResult {
            repo_id: "openai/whisper-large-v3".to_owned(),
            pipeline_tag: Some("automatic-speech-recognition".to_owned()),
            category: ModelCategory::Other,
            downloads: 120_000,
            likes: 3_500,
            gated: false,
            supported: false,
            supported_categories: vec![ModelCategory::Other],
            lora: None,
        }],
        hf_cached_models: vec![CachedModel {
            repo_id: "fal/AuraFlow-v0.3".to_owned(),
            category: ModelCategory::ImageGeneration,
            size_bytes: 14_000_000_000,
            snapshot_count: 1,
            path: PathBuf::from("/tmp/auraflow"),
            gguf_files: Vec::new(),
            gguf_variants: Vec::new(),
            mmproj_files: Vec::new(),
            cached_weight_files: Vec::new(),
            supported: false,
            detected_adapter: None,
            supported_categories: Vec::new(),
            incomplete: false,
            incomplete_bytes: 0,
            incomplete_blob_count: 0,
            pending_download_selection: None,
            lora: None,
        }],
        ..State::default()
    };

    let mut rt = Runtime::new(init_state, view, (1280.0, 1200.0), env);
    rt.frame(0.0);

    // Supported-only starts ON: unsupported search result is hidden with an explanatory hint.
    assert!(rt.state.hf_search_supported_only);
    assert!(rt.find("hf-filter-supported").is_some());
    assert!(rt.find("hf-result-0").is_none());
    assert!(rt.find("hf-search-hidden-note").is_some());

    // Unsupported cached model stays visible with an Unsupported badge AND deletable!
    assert!(rt.find("hf-unsupported-hf-cat-image-0").is_some());
    assert!(rt.find("hf-delete-hf-cat-image-0").is_some());

    // Toggling Supported-only OFF reveals all Hub search results.
    rt.click("hf-filter-supported");
    assert!(!rt.state.hf_search_supported_only);
    assert!(rt.find("hf-result-0").is_some());
    assert!(rt.find("hf-search-hidden-note").is_none());
}

#[test]
fn multi_capability_minimax_h3_is_selectable_in_both_video_and_audio_dropdowns() {
    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let mut proj = Project::new("Omni Model Test");
    let mut vid = WorkItem::new_video("vid-1", "Wan Clip");
    vid.audio.enabled = true;
    proj.work_items.push(vid);

    let mut init_state = State {
        active_project: Some(ProjectHandle {
            root: PathBuf::from("/workspace/omni-test"),
            project: proj,
        }),
        hf_cached_models: vec![CachedModel {
            repo_id: "MiniMaxAI/MiniMax-H3".to_owned(),
            category: ModelCategory::VideoGeneration,
            size_bytes: 65_000_000_000,
            snapshot_count: 1,
            path: PathBuf::from("/tmp/minimax-h3"),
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
        }],
        ..State::default()
    };
    init_state.expanded_items.insert("vid-1".to_owned());
    init_state
        .expanded_audio_sections
        .insert("vid-1".to_owned());
    init_state.workspace_editor_split_frac = 0.62;
    init_state.select_tree_node(TreeSelection::WorkItemAudioConfig("vid-1".to_owned()));

    let mut rt = Runtime::new(init_state, view, (1280.0, 1400.0), env);
    rt.frame(0.0);

    // Tuning menu is locked to the selected model; model dropdowns live in the work item tree.
    assert!(rt.find("wi-audio-model-locked").is_some());
    assert!(rt.find("dd-wi-audio-model").is_none());

    // On a Wan 2.2 Video work item, MiniMax-H3 appears first (cached) in the Audio Model dropdown.
    // Changing an already-selected model pops the reset warning modal first.
    rt.click("dd-wi-audio-model-0");
    rt.click("dd-opt-wi-audio-model-0-0");
    assert!(rt.find("model-change-confirm-modal").is_some());
    rt.click("model-change-confirm");
    assert!(rt.find("model-change-confirm-modal").is_none());
    let wi = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
    assert_eq!(wi.adapter, crate::project::ModelAdapter::Wan22);
    assert_eq!(wi.audio.model_id, "MiniMaxAI/MiniMax-H3");
    assert_eq!(wi.audio.adapter, crate::project::ModelAdapter::MiniMaxH3);

    // And MiniMax-H3 ALSO appears right after the built-in Video Post-Process entry in the Video Model dropdown!
    rt.click("dd-wi-model-0");
    rt.click("dd-opt-wi-model-0-1");
    assert!(rt.find("model-change-confirm-modal").is_some());
    rt.click("model-change-confirm");
    let wi2 = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
    assert_eq!(wi2.model_id, "MiniMaxAI/MiniMax-H3");
    assert_eq!(wi2.adapter, crate::project::ModelAdapter::MiniMaxH3);
    assert!(wi2.has_builtin_video_audio());
}

#[test]
fn settings_deps_flags_outdated_packages_and_updates_install_button() {
    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let init_state = State {
        active_menu: Some(MenuTab::Settings),
        deps: DependencyReport {
            checked: true,
            venv_exists: true,
            python_bin_used: ".venv/bin/python".to_owned(),
            items: vec![
                deps::DependencyItem {
                    id: std::borrow::Cow::Borrowed("transformers"),
                    name: std::borrow::Cow::Borrowed("Transformers"),
                    required: true,
                    installed: true,
                    detail: "5.27.1".to_owned(),
                    tooltip: std::borrow::Cow::Borrowed("Transformers"),
                    update_available: Some("5.28.0".to_owned()),
                },
                deps::DependencyItem {
                    id: std::borrow::Cow::Borrowed("mmaudio"),
                    name: std::borrow::Cow::Borrowed("MMAudio (V2A Foley)"),
                    required: false,
                    installed: true,
                    detail: "0.1.0".to_owned(),
                    tooltip: std::borrow::Cow::Borrowed("MMAudio"),
                    update_available: Some("git a1b2c3d".to_owned()),
                },
            ],
        },
        ..State::default()
    };

    let mut rt = Runtime::new(init_state, view, (1280.0, 1400.0), env);
    rt.frame(0.0);

    assert_eq!(rt.state.deps.outdated_count(), 2);
    assert!(rt.find("deps-install-btn").is_some());
    assert!(rt.find("deps-recheck-btn").is_some());
    assert!(rt.find("dep-badge-transformers").is_some());
    assert!(rt.find("dep-badge-mmaudio").is_some());
    let a11y = rt.accessibility_json().to_string();
    assert!(a11y.contains("Update Dependencies (2)"));
    assert!(a11y.contains("UPDATE"));
}

#[test]
fn lan_server_token_uses_copy_button_without_displaying_raw_token() {
    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let mut init_state = State {
        active_menu: Some(MenuTab::Settings),
        ..State::default()
    };
    init_state.config.server.auth_token =
        "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef".to_owned();

    let mut rt = Runtime::new(init_state, view, (1280.0, 1200.0), env);
    rt.frame(0.0);

    assert!(rt.find("server-copy-token-btn").is_some());
    assert!(rt.find("server-regen-token-btn").is_some());
    assert!(
        rt.find("server-auth-token-text").is_none(),
        "raw bearer token text must not be rendered inline"
    );
    let a11y = rt.accessibility_json().to_string();
    assert!(
        !a11y.contains("0123456789abcdef0123456789abcdef"),
        "raw bearer token must not appear in rendered text"
    );

    let (cx, cy) = rt.find("server-copy-token-btn").unwrap();
    rt.pointer_down(cx, cy);
    rt.pointer_up(cx, cy);
    rt.frame(1.0 / 60.0);
    assert_eq!(rt.state.status_text, "Copied LAN access token to clipboard");
}

#[test]
fn work_item_progress_resets_step_counters_on_status_transition() {
    use crate::network::{JobOwner, JobPhase, QueuedJobSummary};
    use crate::worker::QueueRunEvent;

    let dir = std::env::temp_dir().join(format!("ligma-progress-reset-{}", project::new_uuid_v4()));
    let mut handle = project::Project::create(&dir, "Progress Reset").unwrap();
    let wi = WorkItem::new_video("vid-1", "Video 1");
    let wi_id = wi.id.clone();
    handle.project.work_items.push(wi);

    let mut init_state = State::default();
    assert!(init_state.apply_event(AppEvent::ProjectOpened(Ok(handle))));
    init_state.remote_queue.push(QueuedJobSummary {
        job_id: "job-1".to_owned(),
        project_name: "Progress Reset".to_owned(),
        owner: JobOwner::Local,
        phase: JobPhase::Running,
        total_items: 1,
        completed_items: 0,
        failed_items: 0,
        active_item_name: Some("Video 1".to_owned()),
        active_message: "Wan 2.2 step 30/30".to_owned(),
        active_step: 30,
        active_total: 30,
        items: vec![network::QueuedJobItemSummary {
            item_id: wi_id.clone(),
            source_work_item_id: Some(wi_id.clone()),
            is_variation: false,
            name: "Video 1".to_owned(),
            kind_badge: "VID".to_owned(),
            subtitle: "Wan2.2-TI2V-5B · seed 42".to_owned(),
            state: crate::queue::WorkItemRunState::Running {
                step: 30,
                total: 30,
                message: "Wan 2.2 step 30/30".to_owned(),
            },
            output_path: None,
            elapsed_ms: None,
            finish_seq: 0,
            dismissed: false,
        }],
    });

    // Video finishes step 30/30, then audio loading emits ItemStatus with tqdm (20/24).
    assert!(init_state.apply_event(AppEvent::QueueEvent {
        project_root: dir.clone(),
        event: QueueRunEvent::ItemStatus {
            work_item_id: wi_id,
            message: "Loading weights: 83% (20/24)".to_owned(),
        },
    }));
    assert_eq!(init_state.remote_queue[0].active_step, 0);
    assert_eq!(init_state.remote_queue[0].active_total, 0);
    assert_eq!(
        init_state.remote_queue[0].active_message,
        "Loading weights: 83% (20/24)"
    );

    let mut rt = Runtime::new(
        init_state,
        view,
        (1120.0, 920.0),
        Env {
            system_dark: true,
            scale: 2.0,
        },
    );
    rt.frame(0.0);
    let a11y = rt.accessibility_json().to_string();
    assert!(a11y.contains("Loading weights: 83% (20/24)"));
    assert!(
        !a11y.contains("(30/30)"),
        "stale video step count must not appear during audio loading"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn standalone_audio_work_item_tuning_and_non_autoplaying_preview() {
    let dir =
        std::env::temp_dir().join(format!("ligma-standalone-audio-{}", project::new_uuid_v4()));
    let handle = project::Project::create(&dir, "Standalone Audio").unwrap();
    let mut init_state = State::default();
    assert!(init_state.apply_event(AppEvent::ProjectOpened(Ok(handle))));
    let mut rt = Runtime::new(
        init_state,
        view,
        (1280.0, 960.0),
        Env {
            system_dark: true,
            scale: 2.0,
        },
    );
    rt.frame(0.0);

    // Add standalone Audio work item via `+ Audio` button.
    let (ax, ay) = rt.find("wi-add-audio").expect("+ Audio button must exist");
    rt.pointer_down(ax, ay);
    rt.pointer_up(ax, ay);
    rt.frame(1.0 / 60.0);

    let audio_item = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .last()
        .unwrap()
        .clone();
    assert_eq!(audio_item.kind, project::WorkItemKind::AudioGenerate);
    assert!(audio_item.model_id.is_empty());
    assert!(audio_item.output_path.ends_with(".wav"));
    assert_eq!(audio_item.tuning.duration_s, Some(10.0));

    // Select a model first so Audio Tuning unlocks, then verify standalone audio controls appear
    // without image/video width/height controls.
    let mut st2 = rt.state;
    if let Some(h) = st2.active_project.as_mut()
        && let Some(wi) = h
            .project
            .work_items
            .iter_mut()
            .find(|w| w.id == audio_item.id)
    {
        wi.select_model("cvssp/audioldm2-large".to_owned(), None);
    }
    st2.select_tree_node(TreeSelection::WorkItemConfig(audio_item.id.clone()));
    let mut rt2 = Runtime::new(
        st2,
        view,
        (1280.0, 1200.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt2.frame(0.0);
    assert!(rt2.find("dd-wi-model").is_none());
    assert!(rt2.find("wi-model-locked").is_some());
    assert!(rt2.find("wi-duration").is_some());
    assert!(rt2.find("wi-steps").is_some());
    assert!(rt2.find("wi-guidance").is_some());
    assert!(rt2.find("wi-width").is_none());
    assert!(rt2.find("wi-height").is_none());

    // Switch model to MusicGen -> Temperature + Top-K appear, Steps disappears.
    let mut st3 = rt2.state;
    if let Some(h) = st3.active_project.as_mut()
        && let Some(wi) = h
            .project
            .work_items
            .iter_mut()
            .find(|w| w.id == audio_item.id)
    {
        wi.select_model("facebook/musicgen-stereo-medium".to_owned(), None);
    }
    let mut rt3 = Runtime::new(
        st3,
        view,
        (1280.0, 1200.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt3.frame(0.0);
    assert!(rt3.find("wi-duration").is_some());
    assert!(rt3.find("wi-audio-temp").is_some());
    assert!(rt3.find("wi-audio-topk").is_some());
    assert!(rt3.find("wi-steps").is_none());

    // Switch model to Suno Bark -> Voice Preset dropdown appears.
    let mut st4 = rt3.state;
    if let Some(h) = st4.active_project.as_mut()
        && let Some(wi) = h
            .project
            .work_items
            .iter_mut()
            .find(|w| w.id == audio_item.id)
    {
        wi.select_model("suno/bark-small".to_owned(), None);
    }
    let mut rt4 = Runtime::new(
        st4,
        view,
        (1280.0, 1200.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt4.frame(0.0);
    assert!(rt4.find("dd-wi-audio-voice").is_some());

    // Previewing a generated `.wav` file opens the audio player paused (no autoplay).
    let wav_abs = dir.join("outputs").join("audio-1.wav");
    std::fs::create_dir_all(wav_abs.parent().unwrap()).unwrap();
    std::fs::write(&wav_abs, b"RIFF\x24\x00\x00\x00WAVEfmt ").unwrap();
    rt4.state
        .open_native_media_preview("outputs/audio-1.wav".to_owned(), wav_abs, 12345, true);
    let player = rt4
        .state
        .media_player
        .as_ref()
        .expect("audio player created");
    assert!(
        !player.is_playing(),
        "audio preview must NOT autoplay; user must click Play"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn model_selection_first_in_tree_disables_tuning_and_warns_on_change() {
    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let mut proj = Project::new("Model Reset Warning");
    let mut vid = WorkItem::new_video("vid-1", "Scene Clip");
    vid.model_id.clear();
    vid.audio.model_id.clear();
    vid.audio.enabled = true;
    proj.work_items.push(vid);

    let mut init_state = State {
        active_project: Some(ProjectHandle {
            root: PathBuf::from("/workspace/model-warn"),
            project: proj,
        }),
        hf_cached_models: vec![
            CachedModel {
                repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned(),
                category: ModelCategory::VideoGeneration,
                size_bytes: 11_000_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/tmp/wan22"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(ModelAdapter::Wan22),
                supported_categories: vec![ModelCategory::VideoGeneration],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "Lightricks/LTX-Video".to_owned(),
                category: ModelCategory::VideoGeneration,
                size_bytes: 5_000_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/tmp/ltx"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(ModelAdapter::LtxVideo),
                supported_categories: vec![ModelCategory::VideoGeneration],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "cvssp/audioldm2-large".to_owned(),
                category: ModelCategory::AudioGeneration,
                size_bytes: 5_000_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/tmp/audioldm2"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(ModelAdapter::AudioLdm2),
                supported_categories: vec![ModelCategory::AudioGeneration],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "facebook/musicgen-stereo-medium".to_owned(),
                category: ModelCategory::AudioGeneration,
                size_bytes: 3_500_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/tmp/musicgen"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(ModelAdapter::MusicGen),
                supported_categories: vec![ModelCategory::AudioGeneration],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
        ],
        ..State::default()
    };
    init_state.expanded_items.insert("vid-1".to_owned());
    init_state
        .expanded_audio_sections
        .insert("vid-1".to_owned());
    init_state.workspace_editor_split_frac = 0.65;

    let mut rt = Runtime::new(init_state, view, (1280.0, 1400.0), env);
    rt.frame(0.0);

    // Model dropdown is strictly the FIRST field in both the work item and its Audio sub-item.
    let model_y = rt.find("dd-wi-model-0").expect("work item model dd").1;
    let prompt_y = rt.find("tree-wi-0-prompt").expect("work item prompt").1;
    assert!(
        model_y < prompt_y,
        "Model selection must appear before Prompt"
    );

    let audio_model_y = rt
        .find("dd-wi-audio-model-0")
        .expect("audio sub-item model dd")
        .1;
    let audio_prompt_y = rt
        .find("tree-wi-0-audio-prompt")
        .expect("audio sub-item prompt")
        .1;
    assert!(
        audio_model_y < audio_prompt_y,
        "Audio Model selection must appear before Audio Prompt"
    );

    // Tuning is disabled for both main work item and audio sub-item until a model is selected.
    rt.click("tree-wi-0-config");
    assert_ne!(
        rt.state.tree_selection,
        TreeSelection::WorkItemConfig("vid-1".to_owned())
    );
    rt.click("tree-wi-0-audio-config");
    assert_ne!(
        rt.state.tree_selection,
        TreeSelection::WorkItemAudioConfig("vid-1".to_owned())
    );

    // First-time model selection applies immediately with no warning modal and unlocks Tuning.
    // Index 0 is the built-in Video Post-Process entry; index 1 is the first cached video model.
    rt.click("dd-wi-model-0");
    rt.click("dd-opt-wi-model-0-1");
    assert!(rt.find("model-change-confirm-modal").is_none());
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0].model_id,
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    );

    // Customize tuning parameters so we can verify full reset on model switch.
    {
        let wi = &mut rt.state.active_project.as_mut().unwrap().project.work_items[0];
        wi.tuning.seed = 777;
        wi.tuning.steps = 45;
        wi.tuning.lora_weights = Some("custom/lora".to_owned());
        wi.tuning.drop_first_frame = true;
    }

    // Switching to another cached video model pops the warning modal; Cancel preserves settings.
    rt.click("dd-wi-model-0");
    rt.click("dd-opt-wi-model-0-2");
    assert!(rt.find("model-change-confirm-modal").is_some());
    rt.click("model-change-cancel");
    assert!(rt.find("model-change-confirm-modal").is_none());
    {
        let wi = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
        assert_eq!(wi.model_id, "Wan-AI/Wan2.2-TI2V-5B-Diffusers");
        assert_eq!(wi.tuning.seed, 777);
        assert_eq!(wi.tuning.steps, 45);
        assert_eq!(wi.tuning.lora_weights.as_deref(), Some("custom/lora"));
    }

    // Confirming the model change switches models and resets all tuning fields to LTX defaults.
    rt.click("dd-wi-model-0");
    rt.click("dd-opt-wi-model-0-2");
    rt.click("model-change-confirm");
    assert!(rt.find("model-change-confirm-modal").is_none());
    {
        let wi = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
        assert_eq!(wi.model_id, "Lightricks/LTX-Video");
        assert_eq!(wi.adapter, ModelAdapter::LtxVideo);
        assert_eq!(wi.tuning.seed, 42);
        assert_eq!(wi.tuning.steps, 30);
        assert_eq!((wi.tuning.width, wi.tuning.height), (832, 480));
        assert_eq!(wi.tuning.lora_weights, None);
        assert!(!wi.tuning.drop_first_frame);
        assert_eq!(wi.tuning.scheduler, None);
    }

    // Now test identical flow on the Audio sub-item + "Don't warn again" checkbox.
    rt.click("dd-wi-audio-model-0");
    rt.click("dd-opt-wi-audio-model-0-0");
    assert!(rt.find("model-change-confirm-modal").is_none());
    {
        let wi = &mut rt.state.active_project.as_mut().unwrap().project.work_items[0];
        assert_eq!(wi.audio.model_id, "cvssp/audioldm2-large");
        wi.audio.tuning.seed = 999;
        wi.audio.tuning.gain_db = -4.5;
    }

    // Switch audio model -> warning appears -> check "Don't warn again" -> confirm.
    rt.click("dd-wi-audio-model-0");
    rt.click("dd-opt-wi-audio-model-0-1");
    assert!(rt.find("model-change-confirm-modal").is_some());
    rt.click("model-change-dont-ask-row");
    rt.click("model-change-confirm");
    assert!(rt.find("model-change-confirm-modal").is_none());
    assert!(!rt.state.config.confirm_model_change_reset);
    {
        let wi = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
        assert_eq!(wi.audio.model_id, "facebook/musicgen-stereo-medium");
        assert_eq!(wi.audio.adapter, ModelAdapter::MusicGen);
        assert_eq!(wi.audio.tuning.seed, 42);
        assert_eq!(wi.audio.tuning.gain_db, 0.0);
        assert_eq!(wi.audio.tuning.temperature, Some(1.0));
        assert_eq!(wi.audio.tuning.top_k, Some(250));
    }

    // Subsequent model switch skips the warning because global setting is now false.
    rt.click("dd-wi-audio-model-0");
    rt.click("dd-opt-wi-audio-model-0-0");
    assert!(rt.find("model-change-confirm-modal").is_none());
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .audio
            .model_id,
        "cvssp/audioldm2-large"
    );
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .audio
            .tuning
            .top_k,
        None
    );

    // Re-enable warning in Settings -> Confirm Model Change toggle.
    rt.click("menu-settings");
    rt.click("settings-confirm-model-change");
    assert!(rt.state.config.confirm_model_change_reset);
}

#[test]
fn prompt_expansion_collapses_under_toggle_and_disables_without_local_llm() {
    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let mut proj = Project::new("Prompt Expansion UI");
    let mut vid = WorkItem::new_video("vid-1", "Warm Clip");
    vid.audio.enabled = true;
    proj.work_items.push(vid);

    let mut init_state = State {
        active_project: Some(ProjectHandle {
            root: PathBuf::from("/workspace/prompt-exp"),
            project: proj,
        }),
        ..State::default()
    };
    init_state.expanded_items.insert("vid-1".to_owned());
    init_state
        .expanded_audio_sections
        .insert("vid-1".to_owned());
    init_state.workspace_editor_split_frac = 0.65;

    let mut rt = Runtime::new(init_state, view, (1280.0, 1400.0), env);
    rt.frame(0.0);

    // 1. Local LLM is NOT set up: Prompt Expansion toggle and chevron are disabled & collapsed.
    assert!(rt.find("tree-wi-0-expand-section").is_some());
    assert!(rt.find("tree-wi-0-expand-toggle").is_some());
    assert!(rt.find("tree-wi-0-expanded").is_none());
    assert!(rt.find("tree-wi-0-expanded-neg").is_none());
    assert!(rt.find("tree-wi-0-audio-expand-section").is_some());
    assert!(rt.find("tree-wi-0-audio-expand-toggle").is_some());
    assert!(rt.find("tree-wi-0-audio-expanded").is_none());
    assert!(rt.find("tree-wi-0-audio-expanded-neg").is_none());

    // Clicking disabled toggles/sections while Local LLM is unconfigured does nothing.
    rt.click("tree-wi-0-expand-toggle");
    rt.click("tree-wi-0-expand-section");
    rt.click("tree-wi-0-audio-expand-toggle");
    rt.click("tree-wi-0-audio-expand-section");
    {
        let wi = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
        assert!(!wi.expand_prompt);
        assert!(!wi.audio.expand_prompt);
    }
    assert!(rt.find("tree-wi-0-expanded").is_none());
    assert!(rt.find("tree-wi-0-audio-expanded").is_none());

    // Tuning pane toggle is also disabled while Local LLM is not set up.
    rt.click("tree-wi-0-config");
    rt.click("wi-expand-prompt");
    assert!(
        !rt.state.active_project.as_ref().unwrap().project.work_items[0].expand_prompt,
        "Tuning Prompt Expansion switch must stay disabled without Local LLM"
    );

    // 2. Configure Local LLM -> Prompt Expansion becomes active & collapsible underneath toggle.
    {
        let sys = &mut rt.state.active_project.as_mut().unwrap().project.system;
        sys.local_llm.enabled = true;
        sys.local_llm.model_id = "Qwen/Qwen3-8B-GGUF".to_owned();
    }
    rt.frame(0.016);

    // Turning Prompt Expansion ON expands Expanded Prompt & Expanded Negative Prompt underneath it.
    rt.click("tree-wi-0-expand-toggle");
    assert!(rt.state.active_project.as_ref().unwrap().project.work_items[0].expand_prompt);
    let toggle_y = rt.find("tree-wi-0-expand-section").unwrap().1;
    let exp_y = rt
        .find("tree-wi-0-expanded")
        .expect("Expanded Prompt must appear underneath toggle")
        .1;
    let exp_neg_y = rt
        .find("tree-wi-0-expanded-neg")
        .expect("Expanded Negative Prompt must appear underneath toggle")
        .1;
    assert!(toggle_y < exp_y && exp_y < exp_neg_y);

    // Clicking the section header collapses the children while keeping expand_prompt enabled.
    rt.click("tree-wi-0-expand-section");
    assert!(rt.find("tree-wi-0-expanded").is_none());
    assert!(rt.find("tree-wi-0-expanded-neg").is_none());
    assert!(rt.state.active_project.as_ref().unwrap().project.work_items[0].expand_prompt);

    // Same collapsible behavior on Audio sub-item.
    rt.click("tree-wi-0-audio-expand-toggle");
    assert!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .audio
            .expand_prompt
    );
    assert!(rt.find("tree-wi-0-audio-expanded").is_some());
    assert!(rt.find("tree-wi-0-audio-expanded-neg").is_some());

    rt.click("tree-wi-0-audio-expand-toggle");
    assert!(
        !rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .audio
            .expand_prompt
    );
    assert!(rt.find("tree-wi-0-audio-expanded").is_none());
    assert!(rt.find("tree-wi-0-audio-expanded-neg").is_none());
}

#[test]
fn toggle_local_and_vision_llm_skip_unsupported_cached_models() {
    let dir = std::env::temp_dir().join(format!(
        "ligma-llm-default-supported-{}",
        project::new_uuid_v4()
    ));
    let handle = project::Project::create(&dir, "LLM Default").unwrap();

    let mut s = State {
        active_project: Some(handle),
        hf_cached_models: vec![
            CachedModel {
                repo_id: "nvidia/NVIDIA-Nemotron-Nano-9B-v2".to_owned(),
                category: ModelCategory::LocalInference,
                size_bytes: 9_000_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/tmp/models--nvidia--nemotron"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: false,
                detected_adapter: None,
                supported_categories: vec![ModelCategory::LocalInference],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "Qwen/Qwen3-VL-8B-Instruct-GGUF".to_owned(),
                category: ModelCategory::LocalInference,
                size_bytes: 5_000_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/tmp/models--qwen--vl"),
                gguf_files: vec!["Qwen3-VL-8B-Q4_K_M.gguf".to_owned()],
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: None,
                supported_categories: vec![ModelCategory::LocalInference],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            CachedModel {
                repo_id: "unsloth/Qwen3-8B-GGUF".to_owned(),
                category: ModelCategory::LocalInference,
                size_bytes: 5_200_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/tmp/models--unsloth--qwen3"),
                gguf_files: vec!["Qwen3-8B-Q4_K_M.gguf".to_owned()],
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: None,
                supported_categories: vec![ModelCategory::LocalInference],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
        ],
        ..State::default()
    };

    s.toggle_local_llm_enabled();
    assert_eq!(
        s.active_project
            .as_ref()
            .unwrap()
            .project
            .system
            .local_llm
            .model_id,
        "unsloth/Qwen3-8B-GGUF",
        "Local LLM toggle must skip unsupported cached models and prefer a supported text LLM"
    );

    s.toggle_vision_llm_enabled();
    assert_eq!(
        s.active_project
            .as_ref()
            .unwrap()
            .project
            .system
            .vision_llm
            .model_id,
        "Qwen/Qwen3-VL-8B-Instruct-GGUF",
        "Vision LLM toggle must skip unsupported cached models and prefer a supported vision LLM"
    );

    // If ONLY unsupported LocalInference models are cached, leave model_id empty.
    let dir2 = std::env::temp_dir().join(format!(
        "ligma-llm-default-unsupported-only-{}",
        project::new_uuid_v4()
    ));
    let handle2 = project::Project::create(&dir2, "Unsupported Only").unwrap();
    let mut s2 = State {
        active_project: Some(handle2),
        hf_cached_models: vec![CachedModel {
            repo_id: "nvidia/NVIDIA-Nemotron-Nano-9B-v2".to_owned(),
            category: ModelCategory::LocalInference,
            size_bytes: 9_000_000_000,
            snapshot_count: 1,
            path: PathBuf::from("/tmp/models--nvidia--nemotron"),
            gguf_files: Vec::new(),
            gguf_variants: Vec::new(),
            mmproj_files: Vec::new(),
            cached_weight_files: Vec::new(),
            supported: false,
            detected_adapter: None,
            supported_categories: vec![ModelCategory::LocalInference],
            incomplete: false,
            incomplete_bytes: 0,
            incomplete_blob_count: 0,
            pending_download_selection: None,
            lora: None,
        }],
        ..State::default()
    };
    s2.toggle_local_llm_enabled();
    s2.toggle_vision_llm_enabled();
    let sys2 = &s2.active_project.as_ref().unwrap().project.system;
    assert!(
        sys2.local_llm.model_id.is_empty(),
        "unsupported model must not be auto-selected for Local LLM"
    );
    assert!(
        sys2.vision_llm.model_id.is_empty(),
        "unsupported model must not be auto-selected for Vision LLM"
    );

    let _ = std::fs::remove_dir_all(&dir);
    let _ = std::fs::remove_dir_all(&dir2);
}

#[test]
fn deps_check_button_stays_within_card_bounds_when_idle_and_checking() {
    let env = Env {
        system_dark: true,
        scale: 1.0,
    };

    for drawer_w in [crate::MIN_DRAWER_W, crate::DEFAULT_DRAWER_W, 360.0] {
        for all_installed in [false, true] {
            for dep_checking in [false, true] {
                let mut init_state = State {
                    active_menu: Some(MenuTab::Settings),
                    drawer_width: drawer_w,
                    dep_checking,
                    ..State::default()
                };
                if all_installed {
                    init_state.deps = deps::DependencyReport {
                        checked: true,
                        venv_exists: true,
                        python_bin_used: ".venv/bin/python".to_owned(),
                        items: vec![deps::DependencyItem {
                            id: std::borrow::Cow::Borrowed("torch"),
                            name: std::borrow::Cow::Borrowed("PyTorch"),
                            required: true,
                            installed: true,
                            detail: "2.6.0".to_owned(),
                            tooltip: std::borrow::Cow::Borrowed("PyTorch"),
                            update_available: None,
                        }],
                    };
                }

                let mut rt = Runtime::new(init_state, view, (1280.0, 1600.0), env);
                rt.frame(0.0);

                let (card_r, _) = rt
                    .presented("settings-deps-card")
                    .expect("settings-deps-card must be presented");
                let (inst_r, _) = rt
                    .presented("deps-install-btn")
                    .expect("deps-install-btn must be presented");
                let (chk_r, _) = rt
                    .presented("deps-recheck-btn")
                    .expect("deps-recheck-btn must be presented");

                let card_left = card_r[0];
                let card_right = card_r[0] + card_r[2];
                let card_top = card_r[1];
                let card_bottom = card_r[1] + card_r[3];

                // Both buttons must stay strictly inside settings-deps-card with padding.
                assert!(
                    inst_r[0] >= card_left + 9.0 && inst_r[0] + inst_r[2] <= card_right - 9.0,
                    "install button out of card bounds at drawer_w={drawer_w} all_installed={all_installed} dep_checking={dep_checking}: card=[{card_left}..{card_right}], inst=[{}..{}]",
                    inst_r[0],
                    inst_r[0] + inst_r[2]
                );
                assert!(
                    chk_r[0] >= card_left + 9.0 && chk_r[0] + chk_r[2] <= card_right - 9.0,
                    "check button out of card bounds at drawer_w={drawer_w} all_installed={all_installed} dep_checking={dep_checking}: card=[{card_left}..{card_right}], chk=[{}..{}]",
                    chk_r[0],
                    chk_r[0] + chk_r[2]
                );
                assert!(
                    chk_r[1] >= card_top + 9.0 && chk_r[1] + chk_r[3] <= card_bottom - 9.0,
                    "check button vertically out of card bounds at drawer_w={drawer_w}: card_y=[{card_top}..{card_bottom}], chk_y=[{}..{}]",
                    chk_r[1],
                    chk_r[1] + chk_r[3]
                );

                // Check button must be wide enough for "Checking..." without text clipping.
                assert!(
                    chk_r[2] >= 90.0,
                    "check button too narrow ({}) at drawer_w={drawer_w} dep_checking={dep_checking}",
                    chk_r[2]
                );

                // Install and Check buttons must never overlap each other.
                let horiz_overlap =
                    inst_r[0] < chk_r[0] + chk_r[2] && chk_r[0] < inst_r[0] + inst_r[2];
                let vert_overlap =
                    inst_r[1] < chk_r[1] + chk_r[3] && chk_r[1] < inst_r[1] + inst_r[3];
                assert!(
                    !(horiz_overlap && vert_overlap),
                    "install and check buttons overlap at drawer_w={drawer_w} dep_checking={dep_checking}"
                );
            }
        }
    }
}

fn collect_a11y_nodes<'a>(node: &'a serde_json::Value, out: &mut Vec<&'a serde_json::Value>) {
    out.push(node);
    if let Some(children) = node.get("children").and_then(|c| c.as_array()) {
        for ch in children {
            collect_a11y_nodes(ch, out);
        }
    }
}

#[test]
fn tuning_default_buttons_selected_for_all_models_and_ux_cleanup() {
    let env = Env {
        system_dark: true,
        scale: 1.0,
    };

    // 1. Verify System Config tree row no longer displays "project.json".
    {
        let mut proj = Project::new("Clean Tree");
        proj.work_items.push(WorkItem::new_image("img-1", "Img 1"));
        let init_state = State {
            active_project: Some(ProjectHandle {
                root: PathBuf::from("/workspace/clean-tree"),
                project: proj,
            }),
            ..State::default()
        };
        let mut rt = Runtime::new(init_state, view, (1280.0, 900.0), env);
        rt.frame(0.0);
        let a11y: serde_json::Value =
            serde_json::from_str(&rt.accessibility_json().to_string()).unwrap();
        let mut nodes = Vec::new();
        collect_a11y_nodes(&a11y, &mut nodes);
        let sys_node = nodes
            .iter()
            .find(|n| n.get("key").and_then(|k| k.as_str()) == Some("tree-system-config"))
            .expect("tree-system-config node must exist");
        assert!(
            !sys_node.to_string().contains("project.json"),
            "System Config button should not display project.json metadata: {sys_node}"
        );
    }

    // Helper to assert every rendered slider "Use Default" checkbox is checked and
    // applicable radio button groups have a selected default.
    let is_checked = |n: &serde_json::Value| {
        n.get("states")
            .and_then(|s| s.as_array())
            .is_some_and(|arr| arr.iter().any(|v| v.as_str() == Some("checked")))
    };
    let assert_tuning_defaults_checked = |rt: &Runtime<State>, context: &str, expect_dims: bool| {
        let a11y: serde_json::Value =
            serde_json::from_str(&rt.accessibility_json().to_string()).unwrap();
        let mut nodes = Vec::new();
        collect_a11y_nodes(&a11y, &mut nodes);

        let default_checkboxes: Vec<_> = nodes
            .iter()
            .filter(|n| {
                n.get("role").and_then(|r| r.as_str()) == Some("check-box")
                    && n.get("key")
                        .and_then(|k| k.as_str())
                        .is_some_and(|k| k.ends_with("-default"))
            })
            .collect();
        assert!(
            !default_checkboxes.is_empty(),
            "Expected at least one Use Default slider checkbox for {context}"
        );
        for cb in &default_checkboxes {
            let key = cb.get("key").and_then(|k| k.as_str()).unwrap_or("?");
            assert!(
                is_checked(cb),
                "Expected Use Default button `{key}` to be selected at startup for {context}, node={cb}"
            );
        }

        if expect_dims {
            let has_aspect = nodes.iter().any(|n| {
                n.get("key")
                    .and_then(|k| k.as_str())
                    .is_some_and(|k| k.starts_with("wi-aspect-"))
                    && is_checked(n)
            });
            let has_size = nodes.iter().any(|n| {
                n.get("key")
                    .and_then(|k| k.as_str())
                    .is_some_and(|k| k.starts_with("wi-size-"))
                    && is_checked(n)
            });
            assert!(
                has_aspect,
                "Expected an Aspect Ratio radio button selected at startup for {context}"
            );
            assert!(
                has_size,
                "Expected an Output Size radio button selected at startup for {context}"
            );
        }

        // If frame / FPS / max-ref / audio-mix radio groups are present, each must have a checked radio.
        for (prefix, group_name) in [
            ("wi-frames-", "Frames"),
            ("wi-fps-", "FPS"),
            ("wi-max-ref-", "Max Ref Dim"),
            ("wi-audio-mix-", "Audio Merge"),
        ] {
            let radios: Vec<_> = nodes
                .iter()
                .filter(|n| {
                    n.get("role").and_then(|r| r.as_str()) == Some("radio-button")
                        && n.get("key")
                            .and_then(|k| k.as_str())
                            .is_some_and(|k| k.starts_with(prefix))
                })
                .collect();
            if !radios.is_empty() {
                assert!(
                    radios.iter().any(|r| is_checked(r)),
                    "Expected a {group_name} radio button selected at startup for {context}"
                );
            }
        }
    };

    // 2. Test all image, video, standalone audio, and concat model variants via `select_model`.
    let cases: &[(&str, project::WorkItemKind, &str)] = &[
        (
            "flux2-klein",
            project::WorkItemKind::ImageGenerate,
            "black-forest-labs/FLUX.2-klein-9b-kv",
        ),
        (
            "flux2-dev",
            project::WorkItemKind::ImageGenerate,
            "black-forest-labs/FLUX.2-dev",
        ),
        (
            "flux1-dev",
            project::WorkItemKind::ImageGenerate,
            "black-forest-labs/FLUX.1-dev",
        ),
        (
            "flux1-schnell",
            project::WorkItemKind::ImageGenerate,
            "black-forest-labs/FLUX.1-schnell",
        ),
        (
            "flux1-kontext",
            project::WorkItemKind::ImageGenerate,
            "black-forest-labs/FLUX.1-Kontext-dev",
        ),
        (
            "ideogram46",
            project::WorkItemKind::ImageGenerate,
            "ideogram-ai/Ideogram-4.6-dev",
        ),
        (
            "qwen-edit",
            project::WorkItemKind::ImageGenerate,
            "unsloth/Qwen-Image-Edit-2511-GGUF",
        ),
        (
            "qwen-image",
            project::WorkItemKind::ImageGenerate,
            "Qwen/Qwen-Image",
        ),
        (
            "qwen-21",
            project::WorkItemKind::ImageGenerate,
            "Qwen/Qwen-Image-2.1",
        ),
        (
            "zimage-turbo",
            project::WorkItemKind::ImageGenerate,
            "Tongyi-MAI/Z-Image-Turbo",
        ),
        (
            "zimage-base",
            project::WorkItemKind::ImageGenerate,
            "Tongyi-MAI/Z-Image",
        ),
        (
            "sdxl",
            project::WorkItemKind::ImageGenerate,
            "stabilityai/stable-diffusion-xl-base-1.0",
        ),
        (
            "sdxl-turbo",
            project::WorkItemKind::ImageGenerate,
            "stabilityai/sdxl-turbo",
        ),
        (
            "sd35",
            project::WorkItemKind::ImageGenerate,
            "stabilityai/stable-diffusion-3.5-large",
        ),
        (
            "sd35-turbo",
            project::WorkItemKind::ImageGenerate,
            "stabilityai/stable-diffusion-3.5-large-turbo",
        ),
        (
            "sd15",
            project::WorkItemKind::ImageGenerate,
            "runwayml/stable-diffusion-v1-5",
        ),
        (
            "hidream-fast",
            project::WorkItemKind::ImageGenerate,
            "HiDream-ai/HiDream-I1-Fast",
        ),
        (
            "hidream-dev",
            project::WorkItemKind::ImageGenerate,
            "HiDream-ai/HiDream-I1-Dev",
        ),
        (
            "hidream-full",
            project::WorkItemKind::ImageGenerate,
            "HiDream-ai/HiDream-I1-Full",
        ),
        (
            "wan22-5b",
            project::WorkItemKind::VideoGenerate,
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        ),
        (
            "wan22-a14b",
            project::WorkItemKind::VideoGenerate,
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        ),
        (
            "minimax-h3",
            project::WorkItemKind::VideoGenerate,
            "MiniMaxAI/MiniMax-H3",
        ),
        (
            "ltx-video",
            project::WorkItemKind::VideoGenerate,
            "Lightricks/LTX-Video",
        ),
        (
            "ltx-25",
            project::WorkItemKind::VideoGenerate,
            "Lightricks/LTX-2.5-Diffusers",
        ),
        (
            "hunyuan-15",
            project::WorkItemKind::VideoGenerate,
            "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
        ),
        (
            "hunyuan-v1",
            project::WorkItemKind::VideoGenerate,
            "tencent/HunyuanVideo",
        ),
        (
            "cogvideox",
            project::WorkItemKind::VideoGenerate,
            "THUDM/CogVideoX-5b",
        ),
        (
            "stable-audio",
            project::WorkItemKind::AudioGenerate,
            "stabilityai/stable-audio-open-1.0",
        ),
        (
            "stable-audio-small",
            project::WorkItemKind::AudioGenerate,
            "stabilityai/stable-audio-open-small",
        ),
        (
            "audioldm2",
            project::WorkItemKind::AudioGenerate,
            "cvssp/audioldm2-large",
        ),
        (
            "musicldm",
            project::WorkItemKind::AudioGenerate,
            "ucsd-reach/musicldm",
        ),
        (
            "musicgen",
            project::WorkItemKind::AudioGenerate,
            "facebook/musicgen-stereo-medium",
        ),
        (
            "mmaudio",
            project::WorkItemKind::AudioGenerate,
            "hkchengrex/MMAudio",
        ),
        (
            "hunyuan-foley",
            project::WorkItemKind::AudioGenerate,
            "tencent/HunyuanVideo-Foley",
        ),
        (
            "tangoflux",
            project::WorkItemKind::AudioGenerate,
            "declare-lab/TangoFlux",
        ),
        (
            "bark",
            project::WorkItemKind::AudioGenerate,
            "suno/bark-small",
        ),
    ];

    for &(tag, kind, model_id) in cases {
        let mut wi = match kind {
            project::WorkItemKind::ImageGenerate => WorkItem::new_image("wi-1", "Item"),
            project::WorkItemKind::VideoGenerate => WorkItem::new_video("wi-1", "Item"),
            project::WorkItemKind::AudioGenerate => WorkItem::new_audio("wi-1", "Item"),
            project::WorkItemKind::VideoConcat => WorkItem::new_concat("wi-1", "Item"),
            project::WorkItemKind::LoraTrain => WorkItem::new_lora_train("wi-1", "Item"),
            project::WorkItemKind::CharacterDataset => {
                WorkItem::new_character_dataset("wi-1", "Item")
            }
            project::WorkItemKind::Story => WorkItem::new_story("wi-1", "Item"),
        };
        wi.model_id.clear();
        wi.select_model(model_id.to_owned(), None);
        let mut proj = Project::new("Defaults Check");
        proj.work_items.push(wi);
        let mut st = State {
            active_project: Some(ProjectHandle {
                root: PathBuf::from("/workspace/defaults-check"),
                project: proj,
            }),
            ..State::default()
        };
        st.select_tree_node(TreeSelection::WorkItemConfig("wi-1".to_owned()));
        let mut rt = Runtime::new(st, view, (1280.0, 2000.0), env);
        rt.frame(0.0);
        let expect_dims = matches!(
            kind,
            project::WorkItemKind::ImageGenerate | project::WorkItemKind::VideoGenerate
        );
        assert_tuning_defaults_checked(&rt, tag, expect_dims);
    }

    // 3. Test Video Audio sub-item tuning across all audio models (and verify no Enable Audio Generation toggle).
    let audio_models = [
        "stabilityai/stable-audio-open-1.0",
        "stabilityai/stable-audio-open-small",
        "cvssp/audioldm2-large",
        "ucsd-reach/musicldm",
        "facebook/musicgen-stereo-medium",
        "hkchengrex/MMAudio",
        "tencent/HunyuanVideo-Foley",
        "declare-lab/TangoFlux",
        "suno/bark-small",
        "Lightricks/LTX-2.5-Diffusers",
        "MiniMaxAI/MiniMax-H3",
    ];
    for model_id in audio_models {
        let mut vid = WorkItem::new_video("vid-1", "Video");
        vid.audio.enabled = true;
        vid.audio.model_id.clear();
        vid.audio
            .select_model_with_adapter(model_id.to_owned(), None);
        let mut proj = Project::new("Audio Defaults");
        proj.work_items.push(vid);
        let mut st = State {
            active_project: Some(ProjectHandle {
                root: PathBuf::from("/workspace/audio-defaults"),
                project: proj,
            }),
            ..State::default()
        };
        st.select_tree_node(TreeSelection::WorkItemAudioConfig("vid-1".to_owned()));
        let mut rt = Runtime::new(st, view, (1280.0, 2000.0), env);
        rt.frame(0.0);
        assert!(
            rt.find("wi-audio-enabled").is_none(),
            "Audio tuning should not duplicate Enable Audio Generation toggle for {model_id}"
        );
        assert_tuning_defaults_checked(&rt, model_id, false);
    }

    // 4. Test fresh constructors (`new_image`, `new_video`, `new_audio`, `new_concat`) and
    // SystemConfig defaults (Local LLM + Vision LLM radio groups).
    for (label, wi, expect_dims, expect_sliders) in [
        ("new_image", WorkItem::new_image("wi-1", "Img"), true, true),
        ("new_video", WorkItem::new_video("wi-1", "Vid"), true, true),
        ("new_audio", WorkItem::new_audio("wi-1", "Aud"), false, true),
        (
            "new_concat",
            WorkItem::new_concat("wi-1", "Cat"),
            false,
            false,
        ),
    ] {
        let mut proj = Project::new("Fresh Defaults");
        proj.work_items.push(wi);
        let mut st = State {
            active_project: Some(ProjectHandle {
                root: PathBuf::from("/workspace/fresh-defaults"),
                project: proj,
            }),
            ..State::default()
        };
        st.select_tree_node(TreeSelection::WorkItemConfig("wi-1".to_owned()));
        let mut rt = Runtime::new(st, view, (1280.0, 2000.0), env);
        rt.frame(0.0);
        if expect_sliders {
            assert_tuning_defaults_checked(&rt, label, expect_dims);
        } else {
            let a11y: serde_json::Value =
                serde_json::from_str(&rt.accessibility_json().to_string()).unwrap();
            let mut nodes = Vec::new();
            collect_a11y_nodes(&a11y, &mut nodes);
            assert!(
                nodes.iter().any(|n| {
                    n.get("key")
                        .and_then(|k| k.as_str())
                        .is_some_and(|k| k.starts_with("wi-fps-"))
                        && is_checked(n)
                }),
                "Expected FPS radio button selected for {label}"
            );
        }
    }

    {
        let mut proj = Project::new("Sys Defaults");
        proj.system.local_llm.enabled = true;
        proj.system.vision_llm.enabled = true;
        let mut st = State {
            active_project: Some(ProjectHandle {
                root: PathBuf::from("/workspace/sys-defaults"),
                project: proj,
            }),
            ..State::default()
        };
        st.select_tree_node(TreeSelection::SystemConfig);
        let mut rt = Runtime::new(st, view, (1280.0, 2000.0), env);
        rt.frame(0.0);
        let a11y: serde_json::Value =
            serde_json::from_str(&rt.accessibility_json().to_string()).unwrap();
        let mut nodes = Vec::new();
        collect_a11y_nodes(&a11y, &mut nodes);
        for prefix in [
            "sys-llm-ctx-",
            "sys-llm-tok-",
            "sys-llm-ngl-",
            "sys-vision-ctx-",
            "sys-vision-tok-",
            "sys-vision-ngl-",
        ] {
            assert!(
                nodes.iter().any(|n| {
                    n.get("key")
                        .and_then(|k| k.as_str())
                        .is_some_and(|k| k.starts_with(prefix))
                        && is_checked(n)
                }),
                "Expected default radio selected for System Config group `{prefix}`"
            );
        }
    }
}

#[test]
fn generate_variations_context_menu_modal_validation_and_restore_flow() {
    let dir = std::env::temp_dir().join(format!("ligma-ui-vars-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("outputs")).unwrap();

    let mut proj = Project::new("Variations UI");
    let mut img = WorkItem::new_image("wi-hero", "Hero Shot");
    img.adapter = crate::project::ModelAdapter::Mock;
    img.model_id = "mock/image".to_owned();
    img.tuning.seed = 42;
    img.output_path = "outputs/hero.png".to_owned();

    let cat = WorkItem::new_concat("wi-cat", "Final Concat");
    proj.work_items = vec![img.clone(), cat];

    let env = Env {
        system_dark: true,
        scale: 1.0,
    };

    // 1. VideoConcat context menu must NOT offer Generate Variations.
    {
        let mut st_cat = State {
            active_project: Some(ProjectHandle {
                root: dir.clone(),
                project: proj.clone(),
            }),
            context_menu: Some(ContextMenuState {
                target: ContextMenuTarget::WorkItem {
                    work_item_id: "wi-cat".to_owned(),
                },
                x: 120.0,
                y: 120.0,
            }),
            ..State::default()
        };
        st_cat.deps.checked = true;
        let mut rt_cat = Runtime::new(st_cat, view, (1200.0, 800.0), env);
        rt_cat.frame(0.0);
        assert!(rt_cat.find("work-item-context-menu").is_some());
        assert!(
            rt_cat.find("ctx-generate-variations").is_none(),
            "VideoConcat should not offer Generate Variations"
        );
    }

    // 2. Seeded Image work item context menu offers Generate Variations... and opens modal.
    let mut st = State {
        active_project: Some(ProjectHandle {
            root: dir.clone(),
            project: proj,
        }),
        context_menu: Some(ContextMenuState {
            target: ContextMenuTarget::WorkItem {
                work_item_id: "wi-hero".to_owned(),
            },
            x: 120.0,
            y: 120.0,
        }),
        ..State::default()
    };
    st.deps.checked = true;
    let mut rt = Runtime::new(st, view, (1200.0, 800.0), env);
    rt.frame(0.0);
    let (vx, vy) = rt
        .find("ctx-generate-variations")
        .expect("Generate Variations menu item should appear for image work items");
    rt.pointer_down(vx, vy);
    rt.pointer_up(vx, vy);
    rt.frame(0.016);
    assert!(rt.state.variations_modal.is_some());
    assert!(rt.find("variations-modal").is_some());
    assert!(rt.find("modal-variations-count").is_some());

    // 3. Validation enforces 1..=100 bounds via real button click.
    for bad in ["0", "101", "abc", ""] {
        rt.state.variations_count_edit.text = bad.to_owned();
        let (sx, sy) = rt
            .find("modal-variations-submit")
            .expect("Generate button should be rendered");
        rt.pointer_down(sx, sy);
        rt.pointer_up(sx, sy);
        rt.frame(0.016);
        assert!(
            rt.state.variations_modal.is_some(),
            "Modal should stay open for invalid count `{bad}`"
        );
        assert!(!rt.state.queue_running);
        assert!(rt.find("modal-variations-error").is_some());
    }

    // 4. Escape closes the modal cleanly.
    let mut tx = rune::Tx::default();
    let handled = crate::on_key(
        &mut rt.state,
        &rune::KeyEvent {
            key: rune::Key::Escape,
            mods: Default::default(),
        },
        &mut tx,
    );
    assert!(handled);
    assert!(rt.state.variations_modal.is_none());

    // 5. Re-open and submit 3 variations in default Batching mode -> queues 3 immutable snapshots
    //    into `project.queued_items` WITHOUT running right away or adding work items to project.
    rt.state.open_variations_modal("wi-hero".to_owned());
    rt.state.variations_count_edit.text = "3".to_owned();
    rt.state.submit_variations_modal();

    assert!(rt.state.variations_modal.is_none());
    assert!(
        !rt.state.queue_running,
        "Batching mode must NOT start variations immediately"
    );
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .len(),
        2,
        "Variations must NOT add work items to the project"
    );
    let queued_vars = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .queued_items
        .clone();
    assert_eq!(queued_vars.len(), 3);
    assert!(
        queued_vars
            .iter()
            .all(|q| q.variation_of.as_deref() == Some("wi-hero"))
    );

    // Click Run Queue -> starts all 3 queued variations together as one batch.
    rt.state.spawn_run_queue();
    assert!(rt.state.queue_running);
    assert!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .is_empty()
    );
    let active_run = rt
        .state
        .active_variation_runs
        .get("wi-hero")
        .expect("ActiveVariationRun should be tracked");
    assert_eq!(active_run.base_work_item_id, "wi-hero");
    assert_eq!(active_run.total, 3);
    assert_eq!(active_run.step_indices.len(), 3);

    // 6. Simulate progress and completion events -> records outputs and restores cleanly.
    let seeds = [11111_u64, 22222_u64, 33333_u64];
    for (idx, seed) in seeds.iter().enumerate() {
        let step_id = queued_vars[idx].id.clone();
        let out_rel = format!("outputs/hero-{seed}.png");
        std::fs::write(dir.join(&out_rel), b"pngdata").unwrap();
        let mut produced = img.clone();
        produced.id = step_id.clone();
        produced.name = format!("Hero Shot (seed {seed})");
        produced.tuning.seed = *seed;
        produced.output_path = out_rel.clone();

        rt.state.apply_event(AppEvent::QueueEvent {
            project_root: dir.clone(),
            event: crate::worker::QueueRunEvent::ItemStarted {
                work_item_id: step_id.clone(),
            },
        });
        rt.state.apply_event(AppEvent::QueueEvent {
            project_root: dir.clone(),
            event: crate::worker::QueueRunEvent::ItemProgress {
                work_item_id: step_id.clone(),
                step: 5,
                total: 10,
                message: "Denoising".to_owned(),
            },
        });
        if idx == 1 {
            rt.frame(0.016);
            assert_eq!(
                rt.state
                    .active_variation_runs
                    .get("wi-hero")
                    .and_then(|r| r.current_variation),
                Some(2)
            );
        }
        rt.state.apply_event(AppEvent::QueueEvent {
            project_root: dir.clone(),
            event: crate::worker::QueueRunEvent::ItemDone {
                work_item_id: step_id,
                output_path: out_rel,
                size_bytes: 7,
                skipped: false,
                elapsed_ms: 500,
                produced_item: Box::new(produced),
                upstream_items: Vec::new(),
                provenance_blobs: Vec::new(),
            },
        });
    }
    rt.state.apply_event(AppEvent::QueueEvent {
        project_root: dir.clone(),
        event: crate::worker::QueueRunEvent::QueueFinished {
            completed: 3,
            failed: 0,
        },
    });

    assert!(!rt.state.queue_running);
    assert!(rt.state.active_variation_runs.is_empty());
    let history = &rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .output_history;
    assert_eq!(history.len(), 3);
    assert_eq!(history[0].path, "outputs/hero-33333.png");
    assert_eq!(history[0].work_item_snapshot.tuning.seed, 33333);

    // Base work item remains untouched with original seed 42.
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .len(),
        2
    );
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .seed,
        42
    );

    // Restoring a standalone variation output restores immediately with that exact winning seed (no dialog).
    let winning_rec_id = history[1].id.clone();
    rt.state
        .restore_work_item_from_output(winning_rec_id.clone());
    assert!(rt.state.restore_output_modal.is_none());
    let items_after = &rt.state.active_project.as_ref().unwrap().project.work_items;
    assert_eq!(items_after.len(), 3);
    assert_eq!(items_after[2].tuning.seed, 22222);

    // 7. In Continuous mode, submitting variations queues AND starts immediately!
    rt.state.config.queue_behavior = crate::config::QueueBehavior::Continuous;
    rt.state.open_variations_modal("wi-hero".to_owned());
    rt.state.variations_count_edit.text = "2".to_owned();
    rt.state.submit_variations_modal();
    assert!(rt.state.queue_running);
    assert_eq!(
        rt.state
            .active_variation_runs
            .get("wi-hero")
            .map(|r| r.total),
        Some(2)
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn workspace_tree_arrow_navigation_respects_collapse_preview_and_text_inputs() {
    use crate::workspace::{PreviewContent, TreeNavNode};
    use rune::{Key, KeyEvent};

    let dir = std::env::temp_dir().join(format!("ligma-tree-nav-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(dir.join("outputs")).unwrap();
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::create_dir_all(dir.join("prompts")).unwrap();
    std::fs::write(dir.join("outputs/cat.png"), b"cat1").unwrap();
    std::fs::write(dir.join("outputs/cat-2.png"), b"cat2").unwrap();
    std::fs::write(dir.join("assets/ref.png"), b"ref1").unwrap();
    std::fs::write(dir.join("prompts/notes.txt"), b"hello").unwrap();

    let mut proj = Project::new("Tree Nav");
    let mut img = WorkItem::new_image("img-1", "Orange Cat");
    img.adapter = ModelAdapter::Flux2KleinKv;
    img.model_id = "black-forest-labs/FLUX.2-klein-9b-kv".to_owned();
    img.prompt = "line 1\nline 2".to_owned();
    img.output_path = "outputs/cat.png".to_owned();

    let mut vid = WorkItem::new_video("vid-1", "Firelight Clip");
    vid.adapter = ModelAdapter::Wan22;
    vid.model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned();
    vid.output_path = "outputs/clip.mp4".to_owned();

    proj.record_output("outputs/cat.png".to_owned(), 4, img.clone(), Vec::new());
    let mut img_var = img.clone();
    img_var.id = "img-1::var-1".to_owned();
    img_var.name = "Orange Cat (seed 99)".to_owned();
    img_var.output_path = "outputs/cat-2.png".to_owned();
    proj.record_output("outputs/cat-2.png".to_owned(), 4, img_var, Vec::new());
    proj.work_items = vec![img, vid];

    let mut files = ProjectFilesSnapshot::default();
    files.prompts.push("prompts/notes.txt".to_owned());
    files.assets.push("assets/ref.png".to_owned());
    files.outputs.push("outputs/cat.png".to_owned());
    files.outputs.push("outputs/cat-2.png".to_owned());
    files.file_sizes.insert("outputs/cat.png".to_owned(), 4);
    files.file_sizes.insert("outputs/cat-2.png".to_owned(), 4);
    files.file_sizes.insert("assets/ref.png".to_owned(), 4);

    let st = State {
        active_project: Some(ProjectHandle {
            root: dir.clone(),
            project: proj,
        }),
        project_files: files,
        ..State::default()
    };
    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let mut rt = Runtime::new(st, view, (1200.0, 800.0), env);
    rt.frame(0.0);

    let send_key = |rt: &mut Runtime<State>, key: Key| {
        rt.key(KeyEvent {
            key,
            mods: Default::default(),
        });
        rt.frame(0.016);
    };

    // Click System Config to put focus inside the workspace tree.
    let (sx, sy) = rt
        .find("tree-system-config")
        .expect("System Config row should exist");
    rt.pointer_down(sx, sy);
    rt.pointer_up(sx, sy);
    rt.frame(0.016);
    assert_eq!(rt.state.tree_nav_focus, Some(TreeNavNode::SystemConfig));

    // Down steps cleanly through section headers, collapsed work items (without expanding!),
    // prompt files, assets, and outputs (newest first).
    let expected_walk = [
        TreeNavNode::WorkItemsSection,
        TreeNavNode::WorkItemHeader("img-1".to_owned()),
        TreeNavNode::WorkItemHeader("vid-1".to_owned()),
        TreeNavNode::PromptFile("prompts/notes.txt".to_owned()),
        TreeNavNode::AssetsSection,
        TreeNavNode::AssetFile("assets/ref.png".to_owned()),
        TreeNavNode::OutputsSection,
        TreeNavNode::OutputFile("outputs/cat-2.png".to_owned()),
        TreeNavNode::OutputFile("outputs/cat.png".to_owned()),
    ];
    for expected in expected_walk {
        send_key(&mut rt, Key::Down);
        assert_eq!(rt.state.tree_nav_focus.as_ref(), Some(&expected));
        if expected == TreeNavNode::WorkItemHeader("img-1".to_owned()) {
            assert!(
                !rt.state.expanded_items.contains("img-1"),
                "ArrowDown must NOT auto-expand collapsed work items"
            );
            assert_eq!(
                rt.state.pending_preview_path.as_deref(),
                Some("outputs/cat.png")
            );
        }
    }
    // Clamped at the last item.
    send_key(&mut rt, Key::Down);
    assert_eq!(
        rt.state.tree_nav_focus,
        Some(TreeNavNode::OutputFile("outputs/cat.png".to_owned()))
    );

    // Left on an output jumps to OutputsSection; Left again collapses OutputsSection;
    // Right expands it; Right again steps to the first output.
    send_key(&mut rt, Key::Left);
    assert_eq!(rt.state.tree_nav_focus, Some(TreeNavNode::OutputsSection));
    assert!(!rt.state.outputs_collapsed);

    send_key(&mut rt, Key::Left);
    assert_eq!(rt.state.tree_nav_focus, Some(TreeNavNode::OutputsSection));
    assert!(rt.state.outputs_collapsed);

    send_key(&mut rt, Key::Right);
    assert_eq!(rt.state.tree_nav_focus, Some(TreeNavNode::OutputsSection));
    assert!(!rt.state.outputs_collapsed);

    send_key(&mut rt, Key::Right);
    assert_eq!(
        rt.state.tree_nav_focus,
        Some(TreeNavNode::OutputFile("outputs/cat-2.png".to_owned()))
    );

    // Home jumps to SystemConfig, then navigate to img-1, expand with Right, walk into
    // Prompt -> Config -> WorkItemOutput (disambiguated from Outputs section!), then collapse.
    send_key(&mut rt, Key::Home);
    assert_eq!(rt.state.tree_nav_focus, Some(TreeNavNode::SystemConfig));

    send_key(&mut rt, Key::Down); // WorkItemsSection
    send_key(&mut rt, Key::Down); // WorkItemHeader("img-1")
    send_key(&mut rt, Key::Right); // Expand img-1
    assert!(rt.state.expanded_items.contains("img-1"));
    assert_eq!(
        rt.state.tree_nav_focus,
        Some(TreeNavNode::WorkItemHeader("img-1".to_owned()))
    );

    send_key(&mut rt, Key::Right); // Step into Prompt
    assert_eq!(
        rt.state.tree_nav_focus,
        Some(TreeNavNode::WorkItemPrompt("img-1".to_owned()))
    );
    send_key(&mut rt, Key::Down); // Tuning (FLUX.2-klein has no negative prompt, LLM is off)
    assert_eq!(
        rt.state.tree_nav_focus,
        Some(TreeNavNode::WorkItemConfig("img-1".to_owned()))
    );
    send_key(&mut rt, Key::Down); // WorkItemOutput("img-1")
    assert_eq!(
        rt.state.tree_nav_focus,
        Some(TreeNavNode::WorkItemOutput("img-1".to_owned()))
    );
    // Left jumps to WorkItemHeader("img-1"), second Left collapses it.
    send_key(&mut rt, Key::Left);
    assert_eq!(
        rt.state.tree_nav_focus,
        Some(TreeNavNode::WorkItemHeader("img-1".to_owned()))
    );
    send_key(&mut rt, Key::Left);
    assert!(!rt.state.expanded_items.contains("img-1"));

    // End jumps to the last visible output.
    send_key(&mut rt, Key::End);
    assert_eq!(
        rt.state.tree_nav_focus,
        Some(TreeNavNode::OutputFile("outputs/cat.png".to_owned()))
    );

    // Global show/hide preview setting is respected AND stale PreviewLoaded events are ignored.
    rt.state.preview = PreviewContent::Empty;
    rt.state.config.preview_enabled = false;
    send_key(&mut rt, Key::Up); // OutputFile("outputs/cat-2.png")
    assert_eq!(
        rt.state.pending_preview_path.as_deref(),
        Some("outputs/cat-2.png")
    );
    let applied_hidden = rt.state.apply_event(AppEvent::PreviewLoaded {
        project_root: dir.clone(),
        rel_path: "outputs/cat-2.png".to_owned(),
        abs_path: dir.join("outputs/cat-2.png"),
        result: None,
        lora_payload: None,
    });
    assert!(
        !applied_hidden,
        "PreviewLoaded must be ignored while previews are globally disabled"
    );
    assert!(matches!(rt.state.preview, PreviewContent::Empty));

    rt.state.config.preview_enabled = true;
    let applied_stale = rt.state.apply_event(AppEvent::PreviewLoaded {
        project_root: dir.clone(),
        rel_path: "outputs/cat.png".to_owned(),
        abs_path: dir.join("outputs/cat.png"),
        result: None,
        lora_payload: None,
    });
    assert!(
        !applied_stale,
        "Out-of-order stale PreviewLoaded for an older selection must be ignored"
    );

    // Text input focus safety: clicking into the Prompt editor keeps Arrow keys in the text field.
    rt.state.expanded_items.insert("img-1".to_owned());
    rt.state
        .select_tree_node(TreeSelection::WorkItemPrompt("img-1".to_owned()));
    // Trigger a frame via harmless click on prompt row, then focus workspace-text-editor.
    let (px, py) = rt
        .find("tree-system-config")
        .expect("System Config row should exist");
    rt.pointer_down(px, py);
    rt.pointer_up(px, py);
    rt.frame(0.016);
    send_key(&mut rt, Key::Down); // WorkItemsSection
    send_key(&mut rt, Key::Down); // WorkItemHeader("img-1")
    send_key(&mut rt, Key::Right); // WorkItemPrompt("img-1")
    assert_eq!(
        rt.state.tree_nav_focus,
        Some(TreeNavNode::WorkItemPrompt("img-1".to_owned()))
    );
    let (ex, ey) = rt
        .find("workspace-text-editor")
        .expect("Prompt text editor should be visible");
    rt.pointer_down(ex, ey);
    rt.pointer_up(ex, ey);
    rt.frame(0.016);
    send_key(&mut rt, Key::Down);
    assert_eq!(
        rt.state.tree_nav_focus,
        Some(TreeNavNode::WorkItemPrompt("img-1".to_owned())),
        "ArrowDown inside a focused text editor must NOT hijack tree selection"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn inline_rename_cancels_silently_on_click_away_and_arrow_keys() {
    use crate::workspace::{PreviewContent, ProjectFilesSnapshot, TreeNavNode, TreeSelection};
    use rune::{Key, KeyEvent};

    let dir = std::env::temp_dir().join(format!(
        "ligma-rename-cancel-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::create_dir_all(dir.join("outputs"));
    std::fs::write(dir.join("outputs/output1.png"), b"png1").unwrap();
    std::fs::write(dir.join("outputs/output2.png"), b"png2").unwrap();

    let mut proj = Project::new("Rename Cancel Test");
    proj.work_items.clear();
    let mut wi1 = WorkItem::new_image("img-1", "Scene One");
    wi1.output_path = "outputs/output1.png".to_owned();
    let mut wi2 = WorkItem::new_image("img-2", "Scene Two");
    wi2.output_path = "outputs/output2.png".to_owned();
    proj.work_items.push(wi1.clone());
    proj.work_items.push(wi2.clone());
    // Record output2 first then output1 so output_history (newest-first) lists
    // tree-output-0 = outputs/output1.png and tree-output-1 = outputs/output2.png.
    let rec2 = proj.record_output("outputs/output2.png".to_owned(), 4, wi2, Vec::new());
    let rec1 = proj.record_output("outputs/output1.png".to_owned(), 4, wi1, Vec::new());
    let out1_key = format!("tree-output-{}", rec1.id);
    let out1_input_key = format!("tree-output-rename-input-{}", rec1.id);
    let out2_key = format!("tree-output-{}", rec2.id);
    let out2_input_key = format!("tree-output-rename-input-{}", rec2.id);

    let mut files = ProjectFilesSnapshot::default();
    files.outputs.push("outputs/output1.png".to_owned());
    files.outputs.push("outputs/output2.png".to_owned());
    files.file_sizes.insert("outputs/output1.png".to_owned(), 4);
    files.file_sizes.insert("outputs/output2.png".to_owned(), 4);

    let mut st = State {
        active_project: Some(ProjectHandle {
            root: dir.clone(),
            project: proj,
        }),
        project_files: files,
        workspace_editor_split_frac: 0.75,
        ..State::default()
    };
    st.expanded_items.insert("img-1".to_owned());
    st.expanded_items.insert("img-2".to_owned());

    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let mut rt = Runtime::new(st, view, (1200.0, 1400.0), env);
    rt.frame(0.0);

    let send_key = |rt: &mut Runtime<State>, key: Key| {
        rt.key(KeyEvent {
            key,
            mods: Default::default(),
        });
        rt.frame(0.016);
    };
    let type_text = |rt: &mut Runtime<State>, text: &str| {
        rt.key(KeyEvent {
            key: Key::Text(text.to_owned()),
            mods: Default::default(),
        });
        rt.frame(0.016);
    };
    // Realistic two-frame click (pointer_down -> frame -> pointer_up -> frame)
    // so any pointer_down focus transition runs before pointer_up press dispatch.
    let real_click = |rt: &mut Runtime<State>, key: &str| {
        let (x, y) = rt
            .find(key)
            .unwrap_or_else(|| panic!("expected element '{key}' to exist"));
        rt.pointer_down(x, y);
        rt.frame(0.016);
        rt.pointer_up(x, y);
        rt.frame(0.016);
    };
    let right_click = |rt: &mut Runtime<State>, key: &str| {
        let (x, y) = rt
            .find(key)
            .unwrap_or_else(|| panic!("expected element '{key}' to exist"));
        rt.secondary_down(x, y);
        rt.frame(0.016);
        rt.secondary_up(x, y);
        rt.frame(0.016);
    };
    let double_click = |rt: &mut Runtime<State>, key: &str| {
        let (x, y) = rt
            .find(key)
            .unwrap_or_else(|| panic!("expected element '{key}' to exist"));
        rt.pointer_down(x, y);
        rt.frame(0.016);
        rt.pointer_up(x, y);
        rt.frame(0.016);
        rt.pointer_down(x, y);
        rt.frame(0.016);
        rt.pointer_up(x, y);
        rt.frame(0.016);
        // Settle focus_when_shown on the newly mounted rename input.
        rt.frame(0.016);
    };

    // 1. Work item Output row: double-click -> type "-edit" -> ArrowDown cancels silently & moves down.
    double_click(&mut rt, "tree-wi-0-output");
    assert!(matches!(
        &rt.state.active_rename,
        Some(crate::ActiveRenameTarget::Output {
            rel_path,
            source: crate::RenameOutputSource::WorkItemRow(wi),
            ..
        }) if rel_path == "outputs/output1.png" && wi == "img-1"
    ));
    assert!(rt.find("tree-wi-0-output-rename-input").is_some());
    assert!(
        rt.state.rename_edit.focused,
        "double-clicking an output must focus the inline rename input immediately"
    );
    type_text(&mut rt, "-edit");
    assert!(rt.state.rename_edit.text.contains("-edit"));

    // Left/Right arrow keys keep editing inside the rename text input.
    send_key(&mut rt, Key::Left);
    assert!(
        rt.state.is_renaming(),
        "ArrowLeft must keep inline rename active for caret navigation"
    );

    // ArrowDown cancels without any prompt, keeps display name intact, returns to neutral state, and moves down.
    send_key(&mut rt, Key::Down);
    assert!(!rt.state.is_renaming());
    assert!(rt.state.notice_modal.is_none());
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .output_display_name_for_path("outputs/output1.png"),
        "Scene One"
    );
    assert!(rt.find("tree-wi-0-output-rename-input").is_none());
    assert!(rt.find("tree-wi-0-output").is_some());
    assert_eq!(
        rt.state.tree_nav_focus,
        Some(TreeNavNode::WorkItemHeader("img-2".to_owned()))
    );

    // 2. Work item Output row via REAL right-click context menu -> type "-edit" -> click another work item cancels silently.
    right_click(&mut rt, "tree-wi-0-output");
    real_click(&mut rt, "ctx-output-rename");
    rt.frame(0.016);
    assert!(matches!(
        &rt.state.active_rename,
        Some(crate::ActiveRenameTarget::Output {
            source: crate::RenameOutputSource::WorkItemRow(wi),
            ..
        }) if wi == "img-1"
    ));
    assert!(rt.find("tree-wi-0-output-rename-input").is_some());
    assert!(rt.state.rename_edit.focused);
    type_text(&mut rt, "-edit");

    real_click(&mut rt, "tree-wi-select-1");
    assert!(!rt.state.is_renaming());
    assert!(rt.state.notice_modal.is_none());
    assert!(rt.find("tree-wi-0-output-rename-input").is_none());
    assert!(rt.find("tree-wi-0-output").is_some());
    assert_eq!(
        rt.state.tree_selection,
        TreeSelection::WorkItemPrompt("img-2".to_owned())
    );

    // 3. Outputs list row: double-click output1 -> type "-edit" -> click output2 cancels silently & selects output2.
    double_click(&mut rt, &out1_key);
    assert!(matches!(
        &rt.state.active_rename,
        Some(crate::ActiveRenameTarget::Output {
            rel_path,
            source: crate::RenameOutputSource::OutputsList,
            ..
        }) if rel_path == "outputs/output1.png"
    ));
    assert!(rt.find(&out1_input_key).is_some());
    assert!(rt.state.rename_edit.focused);
    type_text(&mut rt, "-edit");

    real_click(&mut rt, &out2_key);
    assert!(!rt.state.is_renaming());
    assert!(rt.state.notice_modal.is_none());
    assert!(rt.find(&out1_input_key).is_none());
    assert!(rt.find(&out1_key).is_some());
    assert_eq!(
        rt.state.tree_selection,
        TreeSelection::OutputFile("outputs/output2.png".to_owned())
    );

    // 4. Outputs list row: double-click output2 -> type "-edit" -> ArrowUp cancels silently & selects output1.
    double_click(&mut rt, &out2_key);
    assert!(rt.find(&out2_input_key).is_some());
    assert!(rt.state.rename_edit.focused);
    type_text(&mut rt, "-edit");

    send_key(&mut rt, Key::Up);
    assert!(!rt.state.is_renaming());
    assert!(rt.state.notice_modal.is_none());
    assert!(rt.find(&out2_input_key).is_none());
    assert_eq!(
        rt.state.tree_nav_focus,
        Some(TreeNavNode::OutputFile("outputs/output1.png".to_owned()))
    );

    // 5. Work item name: double-click Scene One -> type " Draft" -> ArrowDown cancels silently & steps to Prompt.
    double_click(&mut rt, "tree-wi-select-0");
    assert_eq!(
        rt.state.active_rename,
        Some(crate::ActiveRenameTarget::WorkItem("img-1".to_owned()))
    );
    assert!(rt.find("tree-wi-rename-input-0").is_some());
    assert!(rt.state.rename_edit.focused);
    type_text(&mut rt, " Draft");

    send_key(&mut rt, Key::Left);
    assert_eq!(
        rt.state.active_rename,
        Some(crate::ActiveRenameTarget::WorkItem("img-1".to_owned()))
    );

    send_key(&mut rt, Key::Down);
    assert!(!rt.state.is_renaming());
    assert!(rt.state.notice_modal.is_none());
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0].name,
        "Scene One"
    );
    assert!(rt.find("tree-wi-rename-input-0").is_none());
    assert!(rt.find("tree-wi-select-0").is_some());
    assert_eq!(
        rt.state.tree_nav_focus,
        Some(TreeNavNode::WorkItemPrompt("img-1".to_owned()))
    );

    // 6. Work item name via REAL right-click -> type " Draft" -> click another work item cancels silently.
    right_click(&mut rt, "tree-wi-select-0");
    real_click(&mut rt, "ctx-rename");
    rt.frame(0.016);
    assert_eq!(
        rt.state.active_rename,
        Some(crate::ActiveRenameTarget::WorkItem("img-1".to_owned()))
    );
    assert!(rt.find("tree-wi-rename-input-0").is_some());
    assert!(rt.state.rename_edit.focused);
    type_text(&mut rt, " Draft");

    real_click(&mut rt, "tree-wi-select-1");
    assert!(!rt.state.is_renaming());
    assert!(rt.state.notice_modal.is_none());
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0].name,
        "Scene One"
    );
    assert_eq!(
        rt.state.tree_selection,
        TreeSelection::WorkItemPrompt("img-2".to_owned())
    );

    // 7. Clicking the OK button inside the rename row still commits the rename (must NOT cancel on blur!).
    double_click(&mut rt, "tree-wi-select-0");
    assert!(rt.find("tree-wi-rename-input-0").is_some());
    assert!(rt.state.rename_edit.focused);
    type_text(&mut rt, " Final");
    real_click(&mut rt, "tree-wi-rename-ok-0");
    assert!(!rt.state.is_renaming());
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0].name,
        "Scene One Final"
    );

    // 8. Clicking non-focusable background space (status bar) also cancels rename silently.
    double_click(&mut rt, "tree-wi-select-0");
    assert!(rt.find("tree-wi-rename-input-0").is_some());
    assert!(rt.state.rename_edit.focused);
    type_text(&mut rt, " Ignored");
    real_click(&mut rt, "status-bar");
    assert!(!rt.state.is_renaming());
    assert!(rt.state.notice_modal.is_none());
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0].name,
        "Scene One Final"
    );

    // 9. Preview rename bar via REAL right-click: clicking another work item OR pressing ArrowDown cancels silently.
    rt.state.preview = PreviewContent::Video {
        rel_path: "outputs/output1.png".to_owned(),
        bytes_len: 4,
    };
    real_click(&mut rt, "tree-system-config"); // rebuild view with video preview visible
    right_click(&mut rt, "preview-video-body");
    real_click(&mut rt, "ctx-output-rename");
    rt.frame(0.016);
    assert!(rt.find("preview-rename-input").is_some());
    assert!(rt.state.rename_edit.focused);
    type_text(&mut rt, "-edit");

    real_click(&mut rt, "tree-wi-select-1");
    assert!(!rt.state.is_renaming());
    assert!(rt.state.notice_modal.is_none());
    assert!(rt.find("preview-rename-input").is_none());

    // Preview rename bar + ArrowDown cancels silently.
    right_click(&mut rt, "preview-video-body");
    real_click(&mut rt, "ctx-output-rename");
    rt.frame(0.016);
    assert!(rt.find("preview-rename-input").is_some());
    assert!(rt.state.rename_edit.focused);
    type_text(&mut rt, "-edit");
    send_key(&mut rt, Key::Down);
    assert!(!rt.state.is_renaming());
    assert!(rt.state.notice_modal.is_none());
    assert!(rt.find("preview-rename-input").is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn immutable_queue_plus_minus_batching_and_continuous_modes_work() {
    use crate::config::QueueBehavior;
    use crate::worker::QueueRunEvent;

    let root = PathBuf::from("/tmp/ligma-immutable-queue-ui-test");
    let mut proj = Project::new("Immutable Queue UI");
    let mut img = WorkItem::new_image("img-001", "Hero Shot");
    img.adapter = ModelAdapter::Mock;
    img.model_id = "mock/image".to_owned();
    img.prompt = "first frozen prompt".to_owned();
    img.tuning.seed = 11;
    proj.work_items = vec![img];

    let mut init_state = State::default();
    init_state.apply_event(AppEvent::ProjectOpened(Ok(ProjectHandle {
        root: root.clone(),
        project: proj,
    })));
    init_state.deps = DependencyReport {
        checked: true,
        venv_exists: true,
        python_bin_used: "python3".to_owned(),
        items: Vec::new(),
    };
    init_state.hardware = Some(HardwareProfile::default());

    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let mut rt = Runtime::new(init_state, view, (1200.0, 800.0), env);
    rt.frame(0.016);

    // 1. Click + to enqueue snapshot #1, then edit the live work item and click + for snapshot #2.
    assert!(rt.find("wi-enqueue-0").is_some());
    assert!(rt.find("wi-toggle-queue-0").is_none());
    rt.click("wi-enqueue-0");
    assert!(rt.find("queue-pending-item-0").is_some());
    assert!(rt.find("queue-pending-remove-0").is_some());

    // Simulate editing the prompt in the editor + changing seed in tuning, then click + for snapshot #2.
    rt.state.editor_text = rune::TextEdit::new("second frozen prompt");
    {
        let wi = &mut rt.state.active_project.as_mut().unwrap().project.work_items[0];
        wi.tuning.seed = 22;
    }
    rt.frame(0.016);
    rt.click("wi-enqueue-0");

    // Further edit live work item (prompt + seed) — queued snapshots must stay completely immutable.
    rt.state.editor_text = rune::TextEdit::new("live edited prompt after queuing");
    {
        let wi = &mut rt.state.active_project.as_mut().unwrap().project.work_items[0];
        wi.prompt = "live edited prompt after queuing".to_owned();
        wi.tuning.seed = 33;
    }
    rt.frame(0.016);

    {
        let q = &rt
            .state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items;
        assert_eq!(q.len(), 2);
        assert_eq!(q[0].item.prompt, "first frozen prompt");
        assert_eq!(q[0].item.tuning.seed, 11);
        assert_eq!(q[1].item.prompt, "second frozen prompt");
        assert_eq!(q[1].item.tuning.seed, 22);
    }
    assert!(rt.find("queue-pending-item-0").is_some());
    assert!(rt.find("queue-pending-item-1").is_some());

    // 2. Click minus (-) on snapshot #1 -> removes only snapshot #1.
    rt.click("queue-pending-remove-0");
    {
        let q = &rt
            .state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items;
        assert_eq!(q.len(), 1);
        assert_eq!(q[0].item.prompt, "second frozen prompt");
        assert_eq!(q[0].item.tuning.seed, 22);
    }

    // 3. Batching (Default): run batch 1, add another item while running, finish batch 1 ->
    // newly added item stays queued and does NOT auto-start.
    assert_eq!(rt.state.config.queue_behavior, QueueBehavior::Batching);
    let first_batch_id = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .queued_items[0]
        .id
        .clone();
    rt.click("queue-run-btn");
    assert!(rt.state.queue_running);
    assert!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .is_empty(),
        "launched snapshots must drain out of pending queue"
    );

    // An ItemPromptExpanded event for the older frozen snapshot must NOT overwrite the newer live prompt!
    rt.state.apply_event(AppEvent::QueueEvent {
        project_root: root.clone(),
        event: QueueRunEvent::ItemPromptExpanded {
            work_item_id: first_batch_id,
            expanded_prompt: "expanded for stale second prompt".to_owned(),
            expanded_negative_prompt: None,
        },
    });
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0].expanded_prompt,
        None
    );

    // Add a new item while batch 1 is running.
    rt.click("wi-enqueue-0");
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .len(),
        1
    );

    // Batch 1 finishes in Batching mode -> pending item waits for user to click Run Queue.
    rt.state.apply_event(AppEvent::QueueEvent {
        project_root: root.clone(),
        event: QueueRunEvent::QueueFinished {
            completed: 1,
            failed: 0,
        },
    });
    assert!(!rt.state.queue_running);
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .len(),
        1
    );

    // 4. Switch global Queue Behavior to Continuous in Settings.
    rt.click("menu-settings");
    assert!(rt.find("settings-queue-batching").is_some());
    assert!(rt.find("settings-queue-continuous").is_some());
    rt.click("settings-queue-continuous");
    assert_eq!(rt.state.config.queue_behavior, QueueBehavior::Continuous);
    rt.click("menu-settings"); // close Settings drawer

    // Start the waiting item, enqueue another while running, then finish -> Continuous auto-starts!
    rt.click("queue-run-btn");
    assert!(rt.state.queue_running);
    rt.click("wi-enqueue-0");
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .len(),
        1
    );
    rt.state.apply_event(AppEvent::QueueEvent {
        project_root: root.clone(),
        event: QueueRunEvent::QueueFinished {
            completed: 1,
            failed: 0,
        },
    });
    assert!(
        rt.state.queue_running,
        "Continuous mode must auto-start newly queued items once the active run finishes"
    );
    assert!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .is_empty()
    );

    // 5. Explicit Cancel in Continuous mode must NOT auto-start pending items.
    rt.click("wi-enqueue-0");
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .len(),
        1
    );
    rt.state.apply_event(AppEvent::QueueEvent {
        project_root: root,
        event: QueueRunEvent::QueueCancelled,
    });
    assert!(!rt.state.queue_running);
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .len(),
        1
    );
}

#[test]
fn completed_and_failed_outputs_do_not_hijack_active_preview() {
    use crate::worker::QueueRunEvent;
    use crate::workspace::{PreviewContent, TreeNavNode};

    let root = PathBuf::from("/tmp/ligma-preview-no-hijack-test");
    let mut proj = Project::new("Preview No Hijack");
    let mut img1 = WorkItem::new_image("img-1", "Hero Cat");
    img1.output_path = "outputs/img-1.png".to_owned();
    img1.inputs.push(WorkInput::AssetFile {
        path: "assets/ref.png".to_owned(),
        role: InputRole::Reference,
    });
    let mut vid1 = WorkItem::new_video("vid-1", "Cat Clip");
    vid1.output_path = "outputs/vid-1.mp4".to_owned();
    vid1.inputs.push(WorkInput::WorkItemOutput {
        work_item_id: "img-1".to_owned(),
        role: InputRole::FirstFrame,
    });
    proj.work_items = vec![img1.clone(), vid1.clone()];

    let mut st = State::default();
    st.apply_event(AppEvent::ProjectOpened(Ok(ProjectHandle {
        root: root.clone(),
        project: proj,
    })));

    let emit_done = |st: &mut State, wi_id: &str, out: &str, item: &WorkItem| {
        st.apply_event(AppEvent::QueueEvent {
            project_root: root.clone(),
            event: QueueRunEvent::ItemDone {
                work_item_id: wi_id.to_owned(),
                output_path: out.to_owned(),
                size_bytes: 123,
                skipped: false,
                elapsed_ms: 500,
                produced_item: Box::new(item.clone()),
                upstream_items: Vec::new(),
                provenance_blobs: Vec::new(),
            },
        });
    };

    // 1. Actively previewing an asset/output -> new output must NOT hijack preview or selection.
    st.tree_selection = TreeSelection::OutputFile("assets/ref.png".to_owned());
    st.tree_nav_focus = Some(TreeNavNode::AssetFile("assets/ref.png".to_owned()));
    st.pending_preview_path = Some("assets/ref.png".to_owned());
    st.preview = PreviewContent::Video {
        rel_path: "assets/ref.mp4".to_owned(),
        bytes_len: 999,
    };
    emit_done(&mut st, "img-1", "outputs/img-1.png", &img1);
    assert_eq!(st.pending_preview_path.as_deref(), Some("assets/ref.png"));
    assert!(matches!(
        &st.preview,
        PreviewContent::Video { rel_path, .. } if rel_path == "assets/ref.mp4"
    ));
    assert_eq!(
        st.tree_selection,
        TreeSelection::OutputFile("assets/ref.png".to_owned())
    );

    // 2. Actively previewing an existing output of the SAME work item -> new output must NOT hijack.
    st.tree_selection = TreeSelection::WorkItemPrompt("img-1".to_owned());
    st.tree_nav_focus = Some(TreeNavNode::WorkItemPrompt("img-1".to_owned()));
    st.pending_preview_path = Some("outputs/img-1.png".to_owned());
    st.preview = PreviewContent::Audio {
        rel_path: "outputs/img-1.wav".to_owned(),
        bytes_len: 500,
    };
    emit_done(&mut st, "img-1", "outputs/img-1_r2.png", &img1);
    assert_eq!(
        st.pending_preview_path.as_deref(),
        Some("outputs/img-1.png")
    );
    assert!(matches!(
        &st.preview,
        PreviewContent::Audio { rel_path, .. } if rel_path == "outputs/img-1.wav"
    ));

    // 3. Actively previewing a reference input of img-1 -> ItemFailed for img-1 must NOT hijack.
    st.tree_selection = TreeSelection::WorkItemInput {
        work_item_id: "img-1".to_owned(),
        input_idx: 0,
    };
    st.tree_nav_focus = Some(TreeNavNode::WorkItemInput {
        work_item_id: "img-1".to_owned(),
        input_idx: 0,
    });
    st.preview = PreviewContent::Video {
        rel_path: "assets/ref.mp4".to_owned(),
        bytes_len: 999,
    };
    st.apply_event(AppEvent::QueueEvent {
        project_root: root.clone(),
        event: QueueRunEvent::ItemFailed {
            work_item_id: "img-1".to_owned(),
            message: "OOM".to_owned(),
            report: ExecutionReport {
                work_item_id: "img-1".to_owned(),
                work_item_name: "Hero Cat".to_owned(),
                stage: "worker".to_owned(),
                summary: "OOM".to_owned(),
                details: String::new(),
                exit_code: None,
            },
        },
    });
    assert!(matches!(
        &st.preview,
        PreviewContent::Video { rel_path, .. } if rel_path == "assets/ref.mp4"
    ));

    // 4. Viewing an unrelated Missing work item (vid-1) -> img-1 finishing must NOT hijack.
    st.tree_selection = TreeSelection::WorkItemPrompt("vid-1".to_owned());
    st.tree_nav_focus = Some(TreeNavNode::WorkItemPrompt("vid-1".to_owned()));
    st.pending_preview_path = Some("outputs/vid-1.mp4".to_owned());
    st.preview = PreviewContent::Missing("outputs/vid-1.mp4".to_owned());
    emit_done(&mut st, "img-1", "outputs/img-1_r3.png", &img1);
    assert_eq!(
        st.pending_preview_path.as_deref(),
        Some("outputs/vid-1.mp4")
    );

    // 5. Viewing Missing placeholder for the EXACT work item that finished -> DOES auto-preview.
    st.tree_selection = TreeSelection::WorkItemPrompt("img-1".to_owned());
    st.tree_nav_focus = Some(TreeNavNode::WorkItemPrompt("img-1".to_owned()));
    st.pending_preview_path = Some("outputs/img-1.png".to_owned());
    st.preview = PreviewContent::Missing("outputs/img-1.png".to_owned());
    emit_done(&mut st, "img-1", "outputs/img-1_r4.png", &img1);
    assert_eq!(
        st.pending_preview_path.as_deref(),
        Some("outputs/img-1_r4.png")
    );

    // 6. Viewing PendingUpstream placeholder for vid-1's input referencing img-1 -> DOES auto-preview.
    st.tree_selection = TreeSelection::WorkItemInput {
        work_item_id: "vid-1".to_owned(),
        input_idx: 0,
    };
    st.tree_nav_focus = Some(TreeNavNode::WorkItemInput {
        work_item_id: "vid-1".to_owned(),
        input_idx: 0,
    });
    st.pending_preview_path = None;
    st.preview = PreviewContent::PendingUpstream {
        upstream_name: "Hero Cat".to_owned(),
        expected_path: "outputs/img-1.png".to_owned(),
    };
    emit_done(&mut st, "img-1", "outputs/img-1_r5.png", &img1);
    assert_eq!(
        st.pending_preview_path.as_deref(),
        Some("outputs/img-1_r5.png")
    );

    // 7. Completely empty preview with nothing selected -> DOES auto-preview.
    st.tree_selection = TreeSelection::None;
    st.tree_nav_focus = None;
    st.pending_preview_path = None;
    st.preview = PreviewContent::Empty;
    emit_done(&mut st, "img-1", "outputs/img-1_r6.png", &img1);
    assert_eq!(
        st.pending_preview_path.as_deref(),
        Some("outputs/img-1_r6.png")
    );
}

#[test]
fn lan_pipelining_option1_continuous_normalization_and_vision_sync_work() {
    use crate::config::{QueueBehavior, RememberedServer};
    use crate::network::ServerInfo;
    use crate::worker::QueueRunEvent;

    let root = PathBuf::from("/tmp/ligma-lan-pipelining-test");
    let mut proj = Project::new("LAN Pipelining Test");
    proj.system.execution_server_id = Some("srv-lan".to_owned());
    proj.system.local_llm.enabled = true;
    proj.system.local_llm.model_id = "Qwen/Qwen3-8B-GGUF".to_owned();

    let mut img1 = WorkItem::new_image("img-1", "Hero Shot");
    img1.adapter = ModelAdapter::Mock;
    img1.model_id = "mock/image".to_owned();
    img1.prompt = "sunset portrait".to_owned();
    img1.inputs.push(WorkInput::AssetFile {
        path: "assets/ref.png".to_owned(),
        role: InputRole::Reference,
    });
    img1.output_path = "outputs/img-1.png".to_owned();

    let mut img2 = WorkItem::new_image("img-2", "Independent Shot");
    img2.adapter = ModelAdapter::Mock;
    img2.model_id = "mock/image".to_owned();
    img2.prompt = "alpine lake".to_owned();
    img2.output_path = "outputs/img-2.png".to_owned();

    let mut vid1 = WorkItem::new_video("vid-1", "Chained Clip");
    vid1.adapter = ModelAdapter::Mock;
    vid1.model_id = "mock/video".to_owned();
    vid1.inputs.push(WorkInput::WorkItemOutput {
        work_item_id: "img-1".to_owned(),
        role: InputRole::FirstFrame,
    });
    vid1.output_path = "outputs/vid-1.mp4".to_owned();

    proj.work_items = vec![img1.clone(), img2.clone(), vid1.clone()];

    let mut init_state = State::default();
    init_state.config.queue_behavior = QueueBehavior::Continuous;
    init_state
        .config
        .upsert_remembered_server(RememberedServer {
            id: "srv-lan".to_owned(),
            name: "Desktop RTX".to_owned(),
            host: "192.168.1.50".to_owned(),
            port: 47820,
            last_gpu_summary: "RTX 4090".to_owned(),
            auth_token: None,
        });
    init_state.remote_server_states.insert(
        "srv-lan".to_owned(),
        crate::RemoteServerState::Connected(Box::new(ServerInfo {
            server_id: "srv-lan".to_owned(),
            server_name: "Desktop RTX".to_owned(),
            hostname: "desktop".to_owned(),
            app_version: "0.1.0".to_owned(),
            port: 47820,
            hardware: HardwareProfile::default(),
            deps: DependencyReport {
                checked: true,
                venv_exists: true,
                python_bin_used: "python3".to_owned(),
                items: Vec::new(),
            },
            cached_models: Vec::new(),
            queue: Vec::new(),
        })),
    );
    init_state.apply_event(AppEvent::ProjectOpened(Ok(ProjectHandle {
        root: root.clone(),
        project: proj,
    })));
    init_state.expanded_items.clear();

    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let mut rt = Runtime::new(init_state, view, (1200.0, 900.0), env);
    rt.frame(0.016);

    // 1. Enqueue Hero Shot (img-1) and click Run Queue -> remote job #1 starts.
    rt.click("wi-enqueue-0");
    let q_img1_id = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .queued_items[0]
        .id
        .clone();
    rt.click("queue-run-btn");
    assert_eq!(rt.state.active_remote_jobs.len(), 1);
    assert_eq!(rt.state.remote_queue.len(), 1);
    let r1_id = rt.state.active_remote_jobs[0].runner_id.clone();

    // 2. Continuous mode on LAN: clicking + on independent img-2 IMMEDIATELY pipelines remote job #2!
    rt.click("wi-enqueue-1");
    assert_eq!(rt.state.active_remote_jobs.len(), 2);
    assert_eq!(rt.state.remote_queue.len(), 2);
    assert!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .is_empty()
    );
    let r2_id = rt.state.active_remote_jobs[1].runner_id.clone();

    // 3. Option 1: clicking + on chained vid-1 while img-1 is still in-flight holds ONLY vid-1
    // in queued_items with deferred_lan_queue_ids + "waiting for Hero Shot" status.
    rt.click("wi-enqueue-2");
    assert_eq!(rt.state.active_remote_jobs.len(), 2);
    let q_vid1 = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .queued_items[0]
        .clone();
    assert!(rt.state.deferred_lan_queue_ids.contains(&q_vid1.id));
    assert_eq!(
        rt.state.in_flight_upstream_name(&q_vid1).as_deref(),
        Some("Hero Shot")
    );

    // 4. Phase 0 Vision I2T + Phase 1 Prompt Expansion for q_img1 MUST both write back to live img-1.
    rt.state.apply_event(AppEvent::RemoteQueueEvent {
        project_root: root.clone(),
        runner_id: r1_id.clone(),
        event: QueueRunEvent::ItemReferenceDescribed {
            work_item_id: q_img1_id.clone(),
            input_idx: 0,
            description: "Portrait subject in golden light".to_owned(),
            source_hash: Some("hash-1".to_owned()),
        },
    });
    rt.state.apply_event(AppEvent::RemoteQueueEvent {
        project_root: root.clone(),
        runner_id: r1_id.clone(),
        event: QueueRunEvent::ItemPromptExpanded {
            work_item_id: q_img1_id.clone(),
            expanded_prompt: "Expanded golden hour portrait".to_owned(),
            expanded_negative_prompt: None,
        },
    });
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .expanded_prompt
            .as_deref(),
        Some("Expanded golden hour portrait")
    );

    // 5. img-1 finishes (with two ItemDone events simulating Num Images = 2):
    //    - remote_queue[0].completed_items counts step ONCE (not 2!)
    //    - OutputRecord.work_item_id is normalized back to "img-1"
    //    - Option 1 IMMEDIATELY streams waiting vid-1 as remote job #3!
    let mut produced_img1 = img1.clone();
    produced_img1.id = q_img1_id.clone();
    rt.state.apply_event(AppEvent::RemoteQueueEvent {
        project_root: root.clone(),
        runner_id: r1_id.clone(),
        event: QueueRunEvent::ItemDone {
            work_item_id: q_img1_id.clone(),
            output_path: "outputs/img-1.png".to_owned(),
            size_bytes: 100,
            skipped: false,
            elapsed_ms: 400,
            produced_item: Box::new(produced_img1.clone()),
            upstream_items: Vec::new(),
            provenance_blobs: Vec::new(),
        },
    });
    rt.state.apply_event(AppEvent::RemoteQueueEvent {
        project_root: root.clone(),
        runner_id: r1_id.clone(),
        event: QueueRunEvent::ItemDone {
            work_item_id: q_img1_id.clone(),
            output_path: "outputs/img-1_b2.png".to_owned(),
            size_bytes: 100,
            skipped: false,
            elapsed_ms: 400,
            produced_item: Box::new(produced_img1.clone()),
            upstream_items: Vec::new(),
            provenance_blobs: Vec::new(),
        },
    });
    assert_eq!(rt.state.remote_queue[0].completed_items, 1);
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .output_history[0]
            .work_item_id,
        "img-1"
    );
    assert_eq!(rt.state.active_remote_jobs.len(), 3);
    assert!(rt.state.deferred_lan_queue_ids.is_empty());
    assert!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .is_empty()
    );

    // 6. Chained vid-1 finishes -> OutputRecord normalizes BOTH produced_item.inputs and upstream_snapshots IDs!
    let r3_id = rt.state.active_remote_jobs[2].runner_id.clone();
    let mut produced_vid1 = vid1.clone();
    produced_vid1.id = q_vid1.id.clone();
    produced_vid1.inputs = vec![WorkInput::WorkItemOutput {
        work_item_id: q_img1_id.clone(),
        role: InputRole::FirstFrame,
    }];
    rt.state.apply_event(AppEvent::RemoteQueueEvent {
        project_root: root.clone(),
        runner_id: r3_id,
        event: QueueRunEvent::ItemDone {
            work_item_id: q_vid1.id.clone(),
            output_path: "outputs/vid-1.mp4".to_owned(),
            size_bytes: 200,
            skipped: false,
            elapsed_ms: 600,
            produced_item: Box::new(produced_vid1),
            upstream_items: vec![produced_img1],
            provenance_blobs: Vec::new(),
        },
    });
    let latest_vid_rec = &rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .output_history[0];
    assert_eq!(latest_vid_rec.work_item_id, "vid-1");
    assert_eq!(
        latest_vid_rec.work_item_snapshot.inputs[0],
        WorkInput::WorkItemOutput {
            work_item_id: "img-1".to_owned(),
            role: InputRole::FirstFrame,
        }
    );
    assert_eq!(latest_vid_rec.upstream_snapshots[0].id, "img-1");

    // 7. Cancelling remote job #2 cancels ONLY job #2 while job #1 & #3 stay active!
    rt.state.cancel_remote_job(&r2_id);
    assert_eq!(rt.state.active_remote_jobs.len(), 2);
    assert!(rt.state.queue_running);

    // 8. Batching mode on LAN: clicking + holds item in queued_items and Run Queue remains available!
    rt.state.config.queue_behavior = QueueBehavior::Batching;
    rt.frame(0.016);
    rt.click("wi-enqueue-1");
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .len(),
        1
    );
    assert!(rt.find("queue-run-btn").is_some());
    rt.click("queue-run-btn");
    assert_eq!(rt.state.active_remote_jobs.len(), 3);
    assert!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .is_empty()
    );
}

#[test]
fn silent_remote_server_auto_reconnect_avoids_flicker_and_clobber() {
    use crate::config::RememberedServer;
    use crate::deps::DependencyReport;
    use crate::hardware::HardwareProfile;
    use crate::network::ServerInfo;

    let root = PathBuf::from("/tmp/ligma-silent-lan-reconnect-test");
    let mut proj = Project::new("LAN Reconnect Test");
    proj.system.execution_server_id = Some("srv-lan".to_owned());

    let mut init_state = State::default();
    init_state.config.remembered_servers.push(RememberedServer {
        id: "srv-lan".to_owned(),
        name: "Desktop RTX".to_owned(),
        host: "192.168.1.50".to_owned(),
        port: 47820,
        last_gpu_summary: "RTX 4090".to_owned(),
        auth_token: Some("secret-token".to_owned()),
    });
    init_state.remote_server_states.insert(
        "srv-lan".to_owned(),
        crate::RemoteServerState::Offline("Could not reach 192.168.1.50:47820".to_owned()),
    );
    init_state.status_text = "Ready".to_owned();
    init_state.client_manual_addr_edit = rune::TextEdit::new("10.0.0.9:47820");
    init_state.client_manual_token_edit = rune::TextEdit::new("in-progress-token");
    init_state.apply_event(AppEvent::ProjectOpened(Ok(ProjectHandle {
        root: root.clone(),
        project: proj,
    })));
    init_state.status_text = "Working".to_owned();

    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let mut rt = Runtime::new(init_state, view, (1200.0, 800.0), env);
    rt.frame(0.016);
    assert!(rt.find("title-remote-offline-warning").is_some());

    // 1. Repeat silent offline probe with same error is idle-quiet and preserves status_text.
    let changed = rt.state.apply_event(AppEvent::RemoteServerProbed {
        remembered_id: Some("srv-lan".to_owned()),
        host: "192.168.1.50".to_owned(),
        port: 47820,
        auth_token: Some("secret-token".to_owned()),
        save_remembered: false,
        silent: true,
        result: Err("Could not reach 192.168.1.50:47820".to_owned()),
    });
    assert!(!changed);
    assert_eq!(rt.state.status_text, "Working");

    // 2. Server starts up (even on a new DHCP IP): silent probe transitions Offline -> Connected,
    //    updates remembered host, preserves user's manual inputs, and swaps title badge to Online.
    let info = ServerInfo {
        server_id: "srv-lan".to_owned(),
        server_name: "Desktop RTX".to_owned(),
        hostname: "desktop".to_owned(),
        app_version: "0.1.0".to_owned(),
        port: 47820,
        hardware: HardwareProfile::default(),
        deps: DependencyReport {
            checked: true,
            venv_exists: true,
            python_bin_used: "python3".to_owned(),
            items: Vec::new(),
        },
        cached_models: Vec::new(),
        queue: Vec::new(),
    };
    let changed = rt.state.apply_event(AppEvent::RemoteServerProbed {
        remembered_id: Some("srv-lan".to_owned()),
        host: "192.168.1.64".to_owned(),
        port: 47820,
        auth_token: Some("secret-token".to_owned()),
        save_remembered: true,
        silent: true,
        result: Ok(info.clone()),
    });
    assert!(changed);
    assert_eq!(rt.state.config.remembered_servers[0].host, "192.168.1.64");
    assert_eq!(rt.state.client_manual_addr_edit.text, "10.0.0.9:47820");
    assert_eq!(rt.state.client_manual_token_edit.text, "in-progress-token");
    assert_eq!(rt.state.status_text, "Connected to LAN server: Desktop RTX");
    rt.click("tree-system-config"); // rebuild view to reflect updated title bar badge
    assert!(rt.find("title-remote-target-badge").is_some());
    assert!(rt.find("title-remote-offline-warning").is_none());

    // 3. Repeat silent connected probe with identical ServerInfo is completely idle-quiet.
    rt.state.status_text = "Idle".to_owned();
    let changed = rt.state.apply_event(AppEvent::RemoteServerProbed {
        remembered_id: Some("srv-lan".to_owned()),
        host: "192.168.1.64".to_owned(),
        port: 47820,
        auth_token: Some("secret-token".to_owned()),
        save_remembered: true,
        silent: true,
        result: Ok(info),
    });
    assert!(!changed);
    assert_eq!(rt.state.status_text, "Idle");

    // 4. Server shuts down: silent probe transitions Connected -> Offline with clean status notice.
    let changed = rt.state.apply_event(AppEvent::RemoteServerProbed {
        remembered_id: Some("srv-lan".to_owned()),
        host: "192.168.1.64".to_owned(),
        port: 47820,
        auth_token: Some("secret-token".to_owned()),
        save_remembered: false,
        silent: true,
        result: Err("connection refused".to_owned()),
    });
    assert!(changed);
    assert_eq!(rt.state.status_text, "LAN server Desktop RTX went offline");
    rt.click("tree-system-config"); // rebuild view to reflect updated title bar badge
    assert!(rt.find("title-remote-offline-warning").is_some());
}

#[test]
fn eager_reference_copy_preserves_across_asset_output_and_generated_wi_deletes() {
    let dir = std::env::temp_dir().join(format!("ligma-eager-ref-preserve-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut handle = Project::create(&dir, "Ref Preservation").unwrap();

    // Seed an asset in assets/ and two work items (img-1 generated, vid-1 chained from img-1).
    std::fs::write(dir.join("assets/cat.png"), b"CAT-ASSET-BYTES-1234").unwrap();
    let mut img1 = WorkItem::new_image("img-1", "Hero Cat");
    img1.output_path = "outputs/hero-cat.png".to_owned();
    let mut vid1 = WorkItem::new_video("vid-1", "Cat Motion");
    vid1.output_path = "outputs/cat-motion.mp4".to_owned();
    vid1.inputs.push(WorkInput::WorkItemOutput {
        work_item_id: "img-1".to_owned(),
        role: InputRole::FirstFrame,
    });
    let mut img2 = WorkItem::new_image("img-2", "Ungenerated Draft");
    img2.output_path = "outputs/draft.png".to_owned();
    let mut vid2 = WorkItem::new_video("vid-2", "Draft Clip");
    vid2.inputs.push(WorkInput::WorkItemOutput {
        work_item_id: "img-2".to_owned(),
        role: InputRole::FirstFrame,
    });

    std::fs::write(dir.join("outputs/hero-cat.png"), b"HERO-OUTPUT-BYTES").unwrap();
    let rec = handle.project.record_output(
        "outputs/hero-cat.png".to_owned(),
        17,
        img1.clone(),
        Vec::new(),
    );
    handle.project.work_items = vec![img1, vid1, img2, vid2];

    let mut state = State {
        active_project: Some(handle),
        ..State::default()
    };

    // 1. Dragging an asset onto img-1 eagerly copies it into `.provenance/<hex16>__cat.png`.
    state.attach_dropped_item_to_work_item(
        "img-1",
        &LigmaDragItem::Asset {
            rel_path: "assets/cat.png".to_owned(),
        },
    );
    let attached_path =
        match &state.active_project.as_ref().unwrap().project.work_items[0].inputs[0] {
            WorkInput::AssetFile { path, .. } => path.clone(),
            other => panic!("expected preserved AssetFile, got {other:?}"),
        };
    assert!(project::is_preserved_input_path(&attached_path));
    assert_eq!(
        project::display_name_for_input_path(&attached_path),
        "cat.png"
    );
    assert!(dir.join(&attached_path).is_file());

    // 2. Deleting the asset from ASSETS keeps img-1's preserved reference intact!
    state.execute_delete_asset("assets/cat.png".to_owned(), false);
    assert!(!dir.join("assets/cat.png").exists());
    assert_eq!(
        state.active_project.as_ref().unwrap().project.work_items[0]
            .inputs
            .len(),
        1
    );
    assert_eq!(
        std::fs::read(dir.join(&attached_path)).unwrap(),
        b"CAT-ASSET-BYTES-1234"
    );

    // 3. Deleting an ALREADY-GENERATED upstream work item (img-1) does NOT open cascade modal;
    //    instead it deletes only img-1 and preserves img-1's output on vid-1!
    state.delete_work_item(0);
    assert!(state.delete_work_item_confirm.is_none());
    let proj = &state.active_project.as_ref().unwrap().project;
    assert_eq!(proj.work_items.len(), 3);
    assert_eq!(proj.work_items[0].id, "vid-1");
    let vid1_ref_path = match &proj.work_items[0].inputs[0] {
        WorkInput::AssetFile { path, .. } => path.clone(),
        other => panic!("expected preserved AssetFile on vid-1, got {other:?}"),
    };
    assert!(project::is_preserved_input_path(&vid1_ref_path));
    assert_eq!(
        project::display_name_for_input_path(&vid1_ref_path),
        "hero-cat.png"
    );
    assert_eq!(
        std::fs::read(dir.join(&vid1_ref_path)).unwrap(),
        b"HERO-OUTPUT-BYTES"
    );
    // img-1's old preserved cat.png blob was unreferenced and auto-pruned by GC!
    assert!(!dir.join(&attached_path).exists());

    // 4. Deleting the output file in OUTPUTS (and Clear Outputs) preserves vid-1's reference!
    state.execute_delete_output("outputs/hero-cat.png".to_owned(), Some(rec.id), false);
    assert!(!dir.join("outputs/hero-cat.png").exists());
    assert!(dir.join(&vid1_ref_path).is_file());
    state.spawn_clear_all_outputs();
    assert!(dir.join(&vid1_ref_path).is_file());

    // 5. Deleting an UNGENERATED upstream work item (img-2, now at idx 1) STILL opens cascade modal!
    state.delete_work_item(1);
    let confirm = state
        .delete_work_item_confirm
        .as_ref()
        .expect("ungenerated upstream must require cascade confirmation");
    assert_eq!(confirm.work_item_id, "img-2");
    assert_eq!(confirm.dependent_ids, vec!["vid-2".to_owned()]);
    state.confirm_delete_work_item_cascade();
    assert_eq!(
        state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .len(),
        1
    );

    // 6. Deleting the last live work item (vid-1) prunes `.provenance/` and drops WORK ITEMS size to 0!
    state.delete_work_item(0);
    assert!(
        state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .is_empty()
    );
    assert!(!dir.join(project::PROVENANCE_DIR).exists());
    assert_eq!(state.project_files.total_work_items_bytes(), 0);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lan_variations_survive_parent_deletion_and_concurrent_pipelining() {
    use crate::config::{QueueBehavior, RememberedServer};
    use crate::deps::DependencyReport;
    use crate::hardware::HardwareProfile;
    use crate::network::ServerInfo;
    use crate::worker::QueueRunEvent;

    let dir =
        std::env::temp_dir().join(format!("ligma-lan-var-delete-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut handle = Project::create(&dir, "LAN Variations Survive Delete").unwrap();
    handle.project.system.execution_server_id = Some("srv-lan".to_owned());

    std::fs::write(dir.join("assets/cat.png"), b"CAT-VAR-REF-BYTES").unwrap();
    let blob_rel = project::archive_work_item_input_to_provenance(&dir, "assets/cat.png")
        .unwrap()
        .unwrap();
    std::fs::remove_file(dir.join("assets/cat.png")).unwrap();

    let mut img1 = WorkItem::new_image("img-1", "Hero Cat");
    img1.adapter = ModelAdapter::Mock;
    img1.model_id = "mock/image".to_owned();
    img1.prompt = "orange cat in studio".to_owned();
    img1.output_path = "outputs/hero-cat.png".to_owned();
    img1.inputs.push(WorkInput::AssetFile {
        path: blob_rel.clone(),
        role: InputRole::Reference,
    });

    let mut img2 = WorkItem::new_image("img-2", "Second Shot");
    img2.adapter = ModelAdapter::Mock;
    img2.model_id = "mock/image".to_owned();
    img2.prompt = "alpine sunrise".to_owned();
    img2.output_path = "outputs/second-shot.png".to_owned();

    handle.project.work_items = vec![img1, img2];

    let mut state = State::default();
    state.config.queue_behavior = QueueBehavior::Continuous;
    state.config.upsert_remembered_server(RememberedServer {
        id: "srv-lan".to_owned(),
        name: "Desktop RTX".to_owned(),
        host: "192.168.1.50".to_owned(),
        port: 47820,
        last_gpu_summary: "RTX 4090".to_owned(),
        auth_token: None,
    });
    state.remote_server_states.insert(
        "srv-lan".to_owned(),
        crate::RemoteServerState::Connected(Box::new(ServerInfo {
            server_id: "srv-lan".to_owned(),
            server_name: "Desktop RTX".to_owned(),
            hostname: "desktop".to_owned(),
            app_version: "0.1.0".to_owned(),
            port: 47820,
            hardware: HardwareProfile::default(),
            deps: DependencyReport {
                checked: true,
                venv_exists: true,
                python_bin_used: "python3".to_owned(),
                items: Vec::new(),
            },
            cached_models: Vec::new(),
            queue: Vec::new(),
        })),
    );
    state.apply_event(AppEvent::ProjectOpened(Ok(handle)));

    // 1. In Batching mode on LAN, enqueueing 2 variations of img-2 holds them in `queued_items`
    //    without starting immediately; clearing them lets us test Continuous mode next.
    state.config.queue_behavior = QueueBehavior::Batching;
    state.enqueue_variations("img-2".to_owned(), 2);
    assert!(state.active_remote_jobs.is_empty());
    assert_eq!(
        state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .len(),
        2
    );
    state
        .active_project
        .as_mut()
        .unwrap()
        .project
        .queued_items
        .clear();

    // 2. Switch to Continuous mode and submit 3 variations of img-1 -> immediately bundles all 3
    //    together and streams to the LAN server!
    state.config.queue_behavior = QueueBehavior::Continuous;
    state.enqueue_variations("img-1".to_owned(), 3);
    assert_eq!(state.active_remote_jobs.len(), 1);
    let var_runner_id = state.active_remote_jobs[0].runner_id.clone();
    let var_steps = state.active_remote_jobs[0].steps.clone();
    assert_eq!(var_steps.len(), 3);
    assert!(
        state.active_remote_jobs[0]
            .variation_runs
            .contains_key("img-1")
    );

    // 2. IMMEDIATELY delete img-1 on the client (which runs provenance GC!).
    //    The `.provenance/` blob MUST remain intact because remote job #1 pins it!
    state.delete_work_item(0);
    assert_eq!(
        state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .len(),
        1
    );
    assert!(
        dir.join(&blob_rel).is_file(),
        "in-flight variation job must protect its preserved reference blob from GC"
    );

    // 3. Pipeline a second LAN batch (img-2 via Continuous mode `+`) while variations run.
    //    Remote job #1's variation tracking must NOT be clobbered!
    state.enqueue_work_item(0);
    assert_eq!(state.active_remote_jobs.len(), 2);
    let other_runner_id = state.active_remote_jobs[1].runner_id.clone();
    assert!(
        state.active_remote_jobs[0]
            .variation_runs
            .contains_key("img-1")
    );

    // 4. Second job finishes first -> must NOT steal or clear variation job #1's tracking!
    state.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir.clone(),
        runner_id: other_runner_id,
        event: QueueRunEvent::QueueFinished {
            completed: 1,
            failed: 0,
        },
    });
    assert_eq!(state.active_remote_jobs.len(), 1);
    assert!(
        state.active_remote_jobs[0]
            .variation_runs
            .contains_key("img-1")
    );

    // 5. All 3 variations stream back from server -> recorded with canonical `img-1` ID,
    //    no phantom `work_item_states` for deleted `img-1`, and full provenance preserved!
    for step in &var_steps {
        let out_rel = step.item.output_path.clone();
        std::fs::write(dir.join(&out_rel), b"VAR-PNG").unwrap();
        let blobs = project::archive_provenance_inputs(&dir, &[(blob_rel.clone(), None)]);
        state.apply_event(AppEvent::RemoteQueueEvent {
            project_root: dir.clone(),
            runner_id: var_runner_id.clone(),
            event: QueueRunEvent::ItemDone {
                work_item_id: step.item.id.clone(),
                output_path: out_rel,
                size_bytes: 7,
                skipped: false,
                elapsed_ms: 250,
                produced_item: Box::new(step.item.clone()),
                upstream_items: Vec::new(),
                provenance_blobs: blobs,
            },
        });
    }
    state.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir.clone(),
        runner_id: var_runner_id,
        event: QueueRunEvent::QueueFinished {
            completed: 3,
            failed: 0,
        },
    });

    assert!(state.active_remote_jobs.is_empty());
    assert!(!state.queue_running);
    assert!(!state.work_item_states.contains_key("img-1"));
    let history = &state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .output_history;
    assert_eq!(history.len(), 3);
    for rec in history {
        assert_eq!(rec.work_item_id, "img-1");
        assert_eq!(rec.work_item_snapshot.id, "img-1");
        assert!(!rec.provenance_blobs.is_empty());
    }
    // Restoring variation #2 immediately brings the deleted work item back with its seed & ref!
    let target_rec_id = history[1].id.clone();
    let expected_seed = history[1].work_item_snapshot.tuning.seed;
    state.restore_work_item_from_output(target_rec_id);
    let restored = state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .last()
        .unwrap();
    assert_eq!(restored.tuning.seed, expected_seed);
    assert!(dir.join(&blob_rel).is_file());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn provenance_gc_guards_stale_epochs_tmp_files_failed_retries_and_preflight() {
    let dir = std::env::temp_dir().join(format!("ligma-prov-gc-races-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let handle = Project::create(&dir, "GC Race Hardening").unwrap();

    // 1. Stale epoch GC aborts cleanly when a newer `.provenance/` file is written concurrently,
    //    and in-progress `.tmp-*` files are never deleted.
    std::fs::write(dir.join("assets/a.png"), b"BLOB-A").unwrap();
    let stale_epoch = project::current_provenance_epoch();
    let blob_a = project::archive_work_item_input_to_provenance(&dir, "assets/a.png")
        .unwrap()
        .unwrap();
    let tmp_file = dir.join(project::PROVENANCE_DIR).join(".tmp-inflight-123");
    std::fs::write(&tmp_file, b"PARTIAL-WRITE").unwrap();

    // Stale GC pass captured `stale_epoch` before `blob_a` was created -> MUST abort (0 removed).
    let removed_stale = project::prune_project_provenance_blobs_with_extra(
        &dir,
        &handle.project,
        &std::collections::HashSet::new(),
        Some(stale_epoch),
    );
    assert_eq!(removed_stale, 0);
    assert!(dir.join(&blob_a).is_file());
    assert!(tmp_file.is_file());

    // Current-epoch GC still preserves `.tmp-*` while pruning unreferenced finalized blobs.
    let cur_epoch = project::current_provenance_epoch();
    let removed_cur = project::prune_project_provenance_blobs_with_extra(
        &dir,
        &handle.project,
        &std::collections::HashSet::new(),
        Some(cur_epoch),
    );
    assert_eq!(removed_cur, 1);
    assert!(!dir.join(&blob_a).exists());
    assert!(tmp_file.is_file());
    let _ = std::fs::remove_file(&tmp_file);

    // 2. Blobs held by `failed_queue_snapshots` (Retry Failed) or open `preflight_modal`
    //    are pinned during GC even after the live work item is deleted.
    let blob_retry = project::archive_work_item_input_to_provenance(&dir, "assets/a.png")
        .unwrap()
        .unwrap();
    let mut wi = WorkItem::new_image("img-fail", "Retry Target");
    wi.inputs.push(WorkInput::AssetFile {
        path: blob_retry.clone(),
        role: InputRole::Reference,
    });
    let mut state = State::default();
    state.apply_event(AppEvent::ProjectOpened(Ok(handle)));
    state.failed_queue_snapshots.insert(
        "q-fail-1".to_owned(),
        crate::project::QueuedWorkItem {
            id: "q-fail-1".to_owned(),
            source_work_item_id: "img-fail".to_owned(),
            item: wi,
            upstream_snapshots: Vec::new(),
            linked_queue_deps: BTreeMap::new(),
            variation_of: None,
            variation_batch_id: None,
            variation_index: None,
            character_shot_id: None,
        },
    );
    state.spawn_prune_provenance_and_rescan();
    assert!(
        dir.join(&blob_retry).is_file(),
        "failed_queue_snapshots must pin preserved reference for Retry Failed"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn per_item_working_queue_separates_in_progress_queued_and_completed_for_lan_and_batching_vs_continuous()
 {
    use crate::RemoteServerState;
    use crate::config::{QueueBehavior, RememberedServer};
    use crate::hardware::{GpuBackend, HardwareProfile, HardwareTier};
    use crate::network::{JobPhase, ServerInfo};
    use crate::queue::WorkItemRunState;

    let dir = std::env::temp_dir().join(format!("ligma-per-item-queue-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut handle = Project::create(&dir, "Eleven Item Queue").unwrap();
    let srv_id = "srv-per-item".to_owned();
    handle.project.system.execution_server_id = Some(srv_id.clone());

    let mut base = WorkItem::new_image("img-base", "Sunset Portrait");
    base.model_id = "mock/image".to_owned();
    base.adapter = project::ModelAdapter::Mock;
    base.prompt = "a warm sunset portrait".to_owned();
    base.output_path = "outputs/portrait.png".to_owned();
    handle.project.work_items.push(base);

    let mut init = State::default();
    init.config.queue_behavior = QueueBehavior::Batching;
    init.config.upsert_remembered_server(RememberedServer {
        id: srv_id.clone(),
        name: "Desktop RTX".to_owned(),
        host: "127.0.0.1".to_owned(),
        port: 47820,
        last_gpu_summary: "RTX 4090".to_owned(),
        auth_token: None,
    });
    init.remote_server_states.insert(
        srv_id.clone(),
        RemoteServerState::Connected(Box::new(ServerInfo {
            server_id: srv_id,
            server_name: "Desktop RTX".to_owned(),
            hostname: "desktop".to_owned(),
            app_version: "0.1.0".to_owned(),
            port: 47820,
            hardware: HardwareProfile {
                backend: GpuBackend::Cuda,
                gpu_name: Some("RTX 4090".to_owned()),
                vram_mb: 24_576,
                system_ram_mb: 65_536,
                tier: HardwareTier::HighVram,
                supports_bf16: true,
                ..HardwareProfile::default()
            },
            deps: crate::deps::DependencyReport {
                checked: true,
                venv_exists: true,
                python_bin_used: "python3".to_owned(),
                items: Vec::new(),
            },
            cached_models: Vec::new(),
            queue: Vec::new(),
        })),
    );
    init.apply_event(AppEvent::ProjectOpened(Ok(handle)));

    // 1. Enqueue 11 immutable snapshots and run them to the LAN server.
    for i in 1..=11u64 {
        init.active_project.as_mut().unwrap().project.work_items[0]
            .tuning
            .seed = 100 + i;
        init.enqueue_work_item(0);
    }
    assert_eq!(
        init.active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .len(),
        11
    );
    init.spawn_run_queue();
    assert_eq!(init.remote_queue.len(), 1);
    assert_eq!(
        init.remote_queue[0].items.len(),
        11,
        "all 11 items must be preserved individually instead of collapsing into 1 task"
    );
    let r1_id = init.remote_queue[0].job_id.clone();
    let step_ids: Vec<String> = init.remote_queue[0]
        .items
        .iter()
        .map(|i| i.item_id.clone())
        .collect();

    // 2. While item #1 is running, stage 2 items for the next batch (Batching mode).
    init.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir.clone(),
        runner_id: r1_id.clone(),
        event: QueueRunEvent::ItemProgress {
            work_item_id: step_ids[0].clone(),
            step: 10,
            total: 20,
            message: "Denoising".to_owned(),
        },
    });
    for i in 12..=13u64 {
        init.active_project.as_mut().unwrap().project.work_items[0]
            .tuning
            .seed = 100 + i;
        init.enqueue_work_item(0);
    }
    assert_eq!(
        init.active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .len(),
        2
    );

    // 3. Complete item #1 -> it must move immediately into COMPLETED while item #2 starts
    //    and items #3..#11 stay in QUEUED (submitted) above Next Batch (#12..#13).
    let produced = init.active_project.as_ref().unwrap().project.work_items[0].clone();
    init.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir.clone(),
        runner_id: r1_id.clone(),
        event: QueueRunEvent::ItemDone {
            work_item_id: step_ids[0].clone(),
            output_path: "outputs/portrait.png".to_owned(),
            size_bytes: 128,
            skipped: false,
            elapsed_ms: 4200,
            produced_item: Box::new(produced),
            upstream_items: Vec::new(),
            provenance_blobs: Vec::new(),
        },
    });
    init.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir.clone(),
        runner_id: r1_id.clone(),
        event: QueueRunEvent::ItemProgress {
            work_item_id: step_ids[1].clone(),
            step: 3,
            total: 20,
            message: "Denoising".to_owned(),
        },
    });

    let mut rt = Runtime::new(
        init,
        view,
        (1280.0, 960.0),
        Env {
            system_dark: true,
            scale: 2.0,
        },
    );
    rt.frame(0.0);

    // Verify all 3 sections exist cleanly separated in vertical order:
    // IN PROGRESS (top) < QUEUED (middle) < COMPLETED (bottom).
    let (_, y_active) = rt
        .find("queue-section-active")
        .expect("IN PROGRESS section header");
    let (_, y_queued) = rt
        .find("queue-section-queued")
        .expect("QUEUED section header");
    let (_, y_completed) = rt
        .find("queue-section-completed")
        .expect("COMPLETED section header");
    assert!(y_active < y_queued, "IN PROGRESS must render above QUEUED");
    assert!(y_queued < y_completed, "QUEUED must render above COMPLETED");

    assert!(rt.find("queue-active-item-0").is_some());
    assert!(rt.find("queue-submitted-item-0").is_some());
    assert!(rt.find("queue-submitted-item-8").is_some()); // 9 remaining submitted items (#3..#11)
    assert!(rt.find("queue-pending-header").is_some());
    assert!(rt.find("queue-pending-item-0").is_some());
    assert!(rt.find("queue-pending-item-1").is_some());
    assert!(rt.find("queue-completed-item-0").is_some());

    let a11y_batch = rt.accessibility_json().to_string();
    assert!(a11y_batch.contains("IN PROGRESS (1)"));
    assert!(a11y_batch.contains("QUEUED (11)")); // 9 submitted + 2 staged next batch
    assert!(a11y_batch.contains("COMPLETED (1)"));
    assert!(a11y_batch.contains("waits for Run Queue"));

    // 4. Mid-run `Clear Done` clears the completed item without touching active or queued items!
    rt.click("working-queue-clear-btn");
    assert!(rt.find("queue-section-completed").is_none());
    assert!(rt.find("queue-active-item-0").is_some());
    assert!(rt.find("queue-submitted-item-0").is_some());
    assert!(rt.find("queue-pending-item-0").is_some());

    // 5. Pipelining Batch 2 to LAN server and receiving `BatchQueued` puts Batch 2 cleanly in
    //    QUEUED (not stuck in IN PROGRESS) with its own Cancel button!
    rt.state.spawn_run_queue();
    assert_eq!(rt.state.remote_queue.len(), 2);
    let r2_id = rt.state.remote_queue[1].job_id.clone();
    rt.state.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir.clone(),
        runner_id: r2_id,
        event: QueueRunEvent::BatchQueued {
            message: "Queued on Desktop RTX".to_owned(),
        },
    });
    assert_eq!(rt.state.remote_queue[1].phase, JobPhase::Queued);
    assert!(
        rt.state.remote_queue[1]
            .items
            .iter()
            .all(|i| i.state == WorkItemRunState::Queued)
    );
    rt.click("tree-system-config"); // trigger view rebuild
    assert!(rt.find("queue-active-item-0").is_some());
    assert!(rt.find("queue-active-item-1").is_none());
    assert!(rt.find("queue-submitted-cancel-1").is_some());

    // 6. Continuous mode badge updates cleanly when staging an item locally while running.
    rt.state.config.queue_behavior = QueueBehavior::Continuous;
    rt.state
        .active_project
        .as_mut()
        .unwrap()
        .project
        .system
        .execution_server_id = None;
    rt.state.enqueue_work_item(0);
    rt.click("tree-system-config");
    let a11y_cont = rt.accessibility_json().to_string();
    assert!(a11y_cont.contains("auto-starts next"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn video_preview_recovers_after_rename_toggle_and_retry_button() {
    use crate::workspace::PreviewContent;

    let dir = std::env::temp_dir().join(format!(
        "ligma-video-preview-recovery-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    let mut handle = Project::create(&dir, "Video Recovery").unwrap();
    let vid = WorkItem::new_video("vid-1", "Hearth Clip");
    std::fs::write(dir.join("outputs/hearth.mp4"), b"FAKE-MP4-BYTES").unwrap();
    handle
        .project
        .record_output("outputs/hearth.mp4".to_owned(), 14, vid.clone(), Vec::new());
    handle.project.work_items.push(vid);

    let mut init = State::default();
    init.apply_event(AppEvent::ProjectOpened(Ok(handle)));
    init.preview = PreviewContent::Video {
        rel_path: "outputs/hearth.mp4".to_owned(),
        bytes_len: 14,
    };
    init.pending_preview_path = Some("outputs/hearth.mp4".to_owned());

    // 1. Renaming a previewed video updates its display name immediately without tearing down
    //    or locking the on-disk video file handle.
    init.begin_rename_output("outputs/hearth.mp4".to_owned());
    init.rename_edit = TextEdit::new("Hearth Clip Renamed");
    init.commit_rename_output();
    assert_eq!(
        init.active_project
            .as_ref()
            .unwrap()
            .project
            .output_display_name_for_path("outputs/hearth.mp4"),
        "Hearth Clip Renamed"
    );
    assert!(
        matches!(
            &init.preview,
            PreviewContent::Video { rel_path, .. } if rel_path == "outputs/hearth.mp4"
        ),
        "preview stays attached to the stable on-disk video file while display name updates"
    );

    // 2. Fallback card exposes both Retry Preview and Open in System Player buttons, and
    //    clicking Retry Preview resets & schedules reload cleanly.
    init.pending_preview_path = None;
    let mut rt = Runtime::new(
        init,
        view,
        (1280.0, 900.0),
        Env {
            system_dark: true,
            scale: 2.0,
        },
    );
    rt.frame(0.0);
    assert!(rt.find("preview-retry-video-btn").is_some());
    assert!(rt.find("preview-open-system-player-btn").is_some());
    rt.click("preview-retry-video-btn");
    assert_eq!(
        rt.state.pending_preview_path.as_deref(),
        Some("outputs/hearth.mp4")
    );

    // 3. Toggling Preview Off -> selecting another item clears stale Video preview so toggling
    //    Preview On never flashes a playerless "Video Output Ready" card, and toggling Preview On
    //    when pending_preview_path is None falls back to reloading the current preview path.
    rt.state.toggle_preview_enabled();
    assert!(!rt.state.config.preview_enabled);
    rt.state.spawn_load_preview("outputs/other.mp4".to_owned());
    assert!(matches!(rt.state.preview, PreviewContent::Empty));
    rt.state.toggle_preview_enabled();
    assert!(rt.state.config.preview_enabled);
    assert_eq!(
        rt.state.pending_preview_path.as_deref(),
        Some("outputs/other.mp4")
    );

    rt.state.pending_preview_path = None;
    rt.state.preview = PreviewContent::Video {
        rel_path: "outputs/hearth-renamed.mp4".to_owned(),
        bytes_len: 14,
    };
    rt.state.config.preview_enabled = false;
    rt.state.toggle_preview_enabled();
    assert_eq!(
        rt.state.pending_preview_path.as_deref(),
        Some("outputs/hearth-renamed.mp4")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn hf_loras_section_search_support_badges_and_cached_table_work() {
    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let klein_lora_meta = crate::hf::cache::LoraMetadata {
        base_models: vec!["black-forest-labs/FLUX.2-klein-9B".to_owned()],
        target_adapter: Some(ModelAdapter::Flux2KleinKv),
        target_variant: Some("klein-9b".to_owned()),
        target_label: "FLUX.2-klein 9B".to_owned(),
        trigger_words: vec!["wtrclr style".to_owned()],
        weight_files: vec![
            crate::hf::cache::CachedFileEntry {
                path: "watercolor_v1.safetensors".to_owned(),
                size_bytes: 240_000_000,
            },
            crate::hf::cache::CachedFileEntry {
                path: "watercolor_v2.safetensors".to_owned(),
                size_bytes: 245_000_000,
            },
        ],
    };
    let unsupported_lora_meta = crate::hf::cache::LoraMetadata {
        base_models: vec!["fal/AuraFlow-v0.3".to_owned()],
        target_adapter: None,
        target_variant: None,
        target_label: "AuraFlow-v0.3".to_owned(),
        trigger_words: Vec::new(),
        weight_files: vec![crate::hf::cache::CachedFileEntry {
            path: "auraflow.safetensors".to_owned(),
            size_bytes: 180_000_000,
        }],
    };

    let init_state = State {
        active_menu: Some(MenuTab::HuggingFace),
        hf_loras_tab: true,
        drawer_width: 440.0,
        hf_cache_loaded: true,
        hf_cached_models: vec![
            CachedModel {
                repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
                category: ModelCategory::ImageGeneration,
                size_bytes: 34_000_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux2-klein"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(ModelAdapter::Flux2KleinKv),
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
                size_bytes: 485_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/klein-lora"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: vec![
                    "watercolor_v1.safetensors".to_owned(),
                    "watercolor_v2.safetensors".to_owned(),
                ],
                supported: true,
                detected_adapter: Some(ModelAdapter::Flux2KleinKv),
                supported_categories: vec![ModelCategory::Lora],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: Some(klein_lora_meta.clone()),
            },
            CachedModel {
                repo_id: "community/auraflow-sketch-lora".to_owned(),
                category: ModelCategory::Lora,
                size_bytes: 180_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/af-lora"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: vec!["auraflow.safetensors".to_owned()],
                supported: false,
                detected_adapter: None,
                supported_categories: vec![ModelCategory::Lora],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: Some(unsupported_lora_meta.clone()),
            },
        ],
        hf_lora_search_results: vec![
            HubModelResult {
                repo_id: "studio/flux2-klein-watercolor-lora".to_owned(),
                pipeline_tag: Some("text-to-image".to_owned()),
                category: ModelCategory::Lora,
                downloads: 4200,
                likes: 180,
                gated: false,
                supported: true,
                supported_categories: vec![ModelCategory::Lora],
                lora: Some(klein_lora_meta),
            },
            HubModelResult {
                repo_id: "community/auraflow-sketch-lora".to_owned(),
                pipeline_tag: Some("text-to-image".to_owned()),
                category: ModelCategory::Lora,
                downloads: 900,
                likes: 45,
                gated: false,
                supported: false,
                supported_categories: vec![ModelCategory::Lora],
                lora: Some(unsupported_lora_meta),
            },
        ],
        ..State::default()
    };

    let mut rt = Runtime::new(init_state, view, (1280.0, 2200.0), env);
    rt.frame(0.0);

    // LoRAs section, supported search result, and Downloaded LoRAs table render cleanly.
    assert!(rt.find("hf-loras-section").is_some());
    assert!(rt.find("hf-lora-result-0").is_some());
    assert!(
        rt.find("hf-lora-result-1").is_none(),
        "unsupported LoRA search result hidden when Supported only is active"
    );
    assert!(rt.find("hf-cat-lora").is_some());
    assert!(rt.find("hf-lora-supported-0").is_some());
    assert!(rt.find("hf-unsupported-hf-cat-lora-1").is_some());

    // Toggling Supported only reveals the unsupported LoRA search result.
    rt.click("hf-lora-filter-supported");
    rt.frame(0.0);
    assert!(!rt.state.hf_lora_search_supported_only);
    assert!(rt.find("hf-lora-result-1").is_some());

    // Expanding multi-file cached LoRA shows per-file delete buttons.
    rt.click("hf-cached-toggle-hf-cat-lora-0");
    rt.frame(0.0);
    assert!(rt.find("hf-cached-lora-file-del-0-0").is_some());
    assert!(rt.find("hf-cached-lora-file-del-0-1").is_some());

    // Right-clicking a cached LoRA shows both Show in File Browser and Show in Web Browser.
    let cached_lora = rt.state.hf_cached_models[1].clone();
    let mut ctx_state = std::mem::take(&mut rt.state);
    ctx_state.context_menu = Some(ContextMenuState {
        target: ContextMenuTarget::HfModel {
            repo_id: cached_lora.repo_id.clone(),
            cached_model: Some(Box::new(cached_lora.clone())),
        },
        x: 120.0,
        y: 220.0,
    });
    let mut rt_ctx = Runtime::new(ctx_state, view, (1280.0, 2200.0), Env::new(true, 1.0));
    rt_ctx.frame(0.0);
    assert!(rt_ctx.find("ctx-hf-show-file-browser").is_some());
    assert!(rt_ctx.find("ctx-hf-show-browser").is_some());
    rt_ctx.click("ctx-hf-show-file-browser");
    rt_ctx.frame(0.0);
    assert!(rt_ctx.state.context_menu.is_none());
    assert!(
        rt_ctx
            .state
            .status_text
            .contains(&cached_lora.path.display().to_string()),
        "expected status to reference revealed cache path, got: {}",
        rt_ctx.state.status_text
    );

    // Uncached search result omits Show in File Browser while keeping Show in Web Browser.
    let mut uncached_state = std::mem::take(&mut rt_ctx.state);
    uncached_state.context_menu = Some(ContextMenuState {
        target: ContextMenuTarget::HfModel {
            repo_id: "org/not-downloaded-yet".to_owned(),
            cached_model: None,
        },
        x: 120.0,
        y: 220.0,
    });
    let mut rt_uncached = Runtime::new(uncached_state, view, (1280.0, 2200.0), Env::new(true, 1.0));
    rt_uncached.frame(0.0);
    assert!(rt_uncached.find("ctx-hf-show-file-browser").is_none());
    assert!(rt_uncached.find("ctx-hf-show-browser").is_some());
}

#[test]
fn simple_tuning_multi_lora_stacking_weight_file_scale_and_trigger_work() {
    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let mut proj = Project::new("LoRA Tuning Test");
    let mut img = WorkItem::new_image("img-1", "Klein Shot");
    img.select_model(
        "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
        Some(ModelAdapter::Flux2KleinKv),
    );
    img.prompt = "a tabby cat by the fireplace".to_owned();
    proj.work_items = vec![img];

    let lora_a = CachedModel {
        repo_id: "studio/klein9b-watercolor-lora".to_owned(),
        category: ModelCategory::Lora,
        size_bytes: 485_000_000,
        snapshot_count: 1,
        path: PathBuf::from("/cache/lora-a"),
        gguf_files: Vec::new(),
        gguf_variants: Vec::new(),
        mmproj_files: Vec::new(),
        cached_weight_files: vec![
            "watercolor_v1.safetensors".to_owned(),
            "watercolor_v2.safetensors".to_owned(),
        ],
        supported: true,
        detected_adapter: Some(ModelAdapter::Flux2KleinKv),
        supported_categories: vec![ModelCategory::Lora],
        incomplete: false,
        incomplete_bytes: 0,
        incomplete_blob_count: 0,
        pending_download_selection: None,
        lora: Some(crate::hf::cache::LoraMetadata {
            base_models: vec!["black-forest-labs/FLUX.2-klein-9B".to_owned()],
            target_adapter: Some(ModelAdapter::Flux2KleinKv),
            target_variant: Some("klein-9b".to_owned()),
            target_label: "FLUX.2-klein 9B".to_owned(),
            trigger_words: vec!["wtrclr style".to_owned()],
            weight_files: vec![
                crate::hf::cache::CachedFileEntry {
                    path: "watercolor_v1.safetensors".to_owned(),
                    size_bytes: 240_000_000,
                },
                crate::hf::cache::CachedFileEntry {
                    path: "watercolor_v2.safetensors".to_owned(),
                    size_bytes: 245_000_000,
                },
            ],
        }),
    };
    let lora_b = CachedModel {
        repo_id: "studio/klein9b-filmgrain-lora".to_owned(),
        category: ModelCategory::Lora,
        size_bytes: 180_000_000,
        snapshot_count: 1,
        path: PathBuf::from("/cache/lora-b"),
        gguf_files: Vec::new(),
        gguf_variants: Vec::new(),
        mmproj_files: Vec::new(),
        cached_weight_files: vec!["filmgrain.safetensors".to_owned()],
        supported: true,
        detected_adapter: Some(ModelAdapter::Flux2KleinKv),
        supported_categories: vec![ModelCategory::Lora],
        incomplete: false,
        incomplete_bytes: 0,
        incomplete_blob_count: 0,
        pending_download_selection: None,
        lora: Some(crate::hf::cache::LoraMetadata {
            base_models: vec!["black-forest-labs/FLUX.2-klein-9b-kv".to_owned()],
            target_adapter: Some(ModelAdapter::Flux2KleinKv),
            target_variant: Some("klein-9b".to_owned()),
            target_label: "FLUX.2-klein 9B".to_owned(),
            trigger_words: Vec::new(),
            weight_files: vec![crate::hf::cache::CachedFileEntry {
                path: "filmgrain.safetensors".to_owned(),
                size_bytes: 180_000_000,
            }],
        }),
    };
    // Incompatible 4B LoRA must NOT appear in the dropdown for a 9B Klein model!
    let lora_4b = CachedModel {
        repo_id: "studio/klein4b-only-lora".to_owned(),
        category: ModelCategory::Lora,
        size_bytes: 120_000_000,
        snapshot_count: 1,
        path: PathBuf::from("/cache/lora-4b"),
        gguf_files: Vec::new(),
        gguf_variants: Vec::new(),
        mmproj_files: Vec::new(),
        cached_weight_files: vec!["klein4b.safetensors".to_owned()],
        supported: true,
        detected_adapter: Some(ModelAdapter::Flux2KleinKv),
        supported_categories: vec![ModelCategory::Lora],
        incomplete: false,
        incomplete_bytes: 0,
        incomplete_blob_count: 0,
        pending_download_selection: None,
        lora: Some(crate::hf::cache::LoraMetadata {
            base_models: vec!["black-forest-labs/FLUX.2-klein-4B".to_owned()],
            target_adapter: Some(ModelAdapter::Flux2KleinKv),
            target_variant: Some("klein-4b".to_owned()),
            target_label: "FLUX.2-klein 4B".to_owned(),
            trigger_words: Vec::new(),
            weight_files: vec![crate::hf::cache::CachedFileEntry {
                path: "klein4b.safetensors".to_owned(),
                size_bytes: 120_000_000,
            }],
        }),
    };

    let mut init_state = State {
        active_project: Some(ProjectHandle {
            root: PathBuf::from("/tmp/ligma-lora-test"),
            project: proj,
        }),
        hf_cached_models: vec![lora_a, lora_b, lora_4b],
        ..State::default()
    };
    init_state.select_tree_node(TreeSelection::WorkItemConfig("img-1".to_owned()));

    let mut rt = Runtime::new(init_state, view, (1280.0, 2200.0), env);
    rt.frame(0.0);

    // Initially no LoRA selected; opening picker shows None + 2 compatible 9B LoRAs (excludes 4B!).
    assert!(rt.find("wi-lora-section").is_some());
    rt.click("dd-wi-lora-pick-new");
    rt.frame(0.0);
    assert!(rt.find("dd-opt-wi-lora-pick-new-0").is_some()); // None
    assert!(rt.find("dd-opt-wi-lora-pick-new-1").is_some()); // lora_a
    assert!(rt.find("dd-opt-wi-lora-pick-new-2").is_some()); // lora_b
    assert!(
        rt.find("dd-opt-wi-lora-pick-new-3").is_none(),
        "4B Klein LoRA must be excluded for 9B Klein base model"
    );

    // Select first LoRA -> card renders with multi-file dropdown, strength slider, editable Trigger & Auto toggle!
    rt.click("dd-opt-wi-lora-pick-new-1");
    rt.frame(0.0);
    assert!(rt.find("wi-lora-card-0").is_some());
    assert!(rt.find("dd-wi-lora-file-0").is_some());
    assert!(rt.find("wi-lora-scale-0-track").is_some());
    assert!(rt.find("wi-lora-trigger-input-0").is_some());
    assert!(rt.find("wi-lora-trigger-auto-0").is_some());

    // Base prompt remains clean while trigger_word + auto_apply_trigger are pre-populated on LoraConfig!
    {
        let wi = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
        assert_eq!(wi.prompt, "a tabby cat by the fireplace");
        assert_eq!(wi.tuning.loras.len(), 1);
        assert_eq!(
            wi.tuning.loras[0].weight_name.as_deref(),
            Some("watercolor_v1.safetensors")
        );
        assert_eq!(
            wi.tuning.loras[0].trigger_word.as_deref(),
            Some("wtrclr style")
        );
        assert!(wi.tuning.loras[0].auto_apply_trigger);
        assert_eq!(
            wi.tuning.active_lora_triggers(),
            vec!["wtrclr style".to_owned()]
        );
    }

    // Toggling Auto off disables automatic injection without losing the trigger text.
    rt.click("wi-lora-trigger-auto-0");
    rt.frame(0.0);
    {
        let wi = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
        assert!(!wi.tuning.loras[0].auto_apply_trigger);
        assert!(wi.tuning.active_lora_triggers().is_empty());
    }
    rt.click("wi-lora-trigger-auto-0");
    rt.frame(0.0);

    // Stack a second LoRA via `+ Add LoRA`!
    rt.click("wi-lora-add");
    rt.frame(0.0);
    assert!(rt.find("wi-lora-card-1").is_some());
    {
        let wi = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
        assert_eq!(wi.tuning.loras.len(), 2);
        assert_eq!(wi.tuning.loras[1].repo_id, "studio/klein9b-filmgrain-lora");
    }

    // Remove second LoRA cleanly.
    rt.click("wi-lora-remove-1");
    rt.frame(0.0);
    assert!(rt.find("wi-lora-card-1").is_none());
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .loras
            .len(),
        1
    );

    // Typing a manual trigger word WITHOUT pressing Enter must live-sync, mark project dirty,
    // survive subsequent slider/toggle mutations, and persist across tree selection switches!
    rt.state.project_dirty = false;
    rt.state.simple_tuning.lora_triggers[0].text = "my custom trigger".to_owned();
    assert!(rt.state.sync_live_editor_state());
    assert!(rt.state.project_dirty);
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .loras[0]
            .trigger_word
            .as_deref(),
        Some("my custom trigger")
    );
    // Idle follow-up poll returns false (no spurious redraws).
    assert!(!rt.state.sync_live_editor_state());

    // Even if another control mutates before poll runs, `mutate_work_item_autosave` flushes first!
    rt.state.simple_tuning.lora_triggers[0].text = "preserved across toggle".to_owned();
    rt.click("wi-lora-trigger-auto-0");
    rt.frame(0.0);
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .loras[0]
            .trigger_word
            .as_deref(),
        Some("preserved across toggle")
    );
    assert_eq!(
        rt.state.simple_tuning.lora_triggers[0].text,
        "preserved across toggle"
    );

    // Switching away to Prompt without pressing Enter flushes, marks dirty, and immediately triggers save!
    rt.state.project_dirty = false;
    let gen_before_switch = rt.state.autosave_gen;
    rt.state.simple_tuning.lora_triggers[0].text = "saved on switch".to_owned();
    rt.state
        .select_tree_node(TreeSelection::WorkItemPrompt("img-1".to_owned()));
    assert!(
        rt.state.autosave_gen > gen_before_switch,
        "switching away after typing trigger word must mark dirty before saving"
    );
    assert!(
        !rt.state.project_dirty,
        "select_tree_node must trigger save and clear project_dirty"
    );
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .loras[0]
            .trigger_word
            .as_deref(),
        Some("saved on switch")
    );
}

#[test]
fn duplicate_audio_preserves_wav_and_variations_restore_never_stacks_seed_suffixes() {
    let dir = std::env::temp_dir().join(format!("ligma-naming-overhaul-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut handle = Project::create(&dir, "Naming Overhaul").unwrap();

    // 1. Duplicating an Audio work item preserves `.wav` and allocates a UUID path, and
    //    duplicating a copy produces `(copy 2)` instead of `(copy) (copy)`.
    let mut aud = WorkItem::new_audio("aud-1", "Rain Loop");
    aud.output_path = handle.project.next_uuid_output_path(Some(&dir), "wav");
    handle.project.work_items.push(aud);

    let mut state = State::default();
    state.apply_event(AppEvent::ProjectOpened(Ok(handle)));
    state.duplicate_work_item(0);
    {
        let p = &state.active_project.as_ref().unwrap().project;
        assert_eq!(p.work_items[1].name, "Rain Loop (copy)");
        assert!(
            p.work_items[1].output_path.ends_with(".wav"),
            "duplicated audio work item must preserve .wav extension, got {}",
            p.work_items[1].output_path
        );
    }
    state.duplicate_work_item(1);
    {
        let p = &state.active_project.as_ref().unwrap().project;
        assert_eq!(
            p.work_items[2].name, "Rain Loop (copy 2)",
            "duplicating a copy must increment cleanly instead of stacking `(copy) (copy)`"
        );
    }

    // 2. Enqueueing variations keeps `item.name` clean (no `(seed XXXX)` baked in), records
    //    editable `display_name` on `OutputRecord`, and restoring + running variations again
    //    NEVER produces `(seed XXXX) (seed YYYY)`.
    {
        let h = state.active_project.as_mut().unwrap();
        let mut img = WorkItem::new_image("img-hero", "Hero Portrait");
        img.output_path = h.project.next_uuid_output_path(Some(&dir), "png");
        h.project.work_items.push(img);
    }
    state.enqueue_variations("img-hero".to_owned(), 2);
    let queued_vars = state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .queued_items
        .clone();
    assert_eq!(queued_vars.len(), 2);
    assert_eq!(queued_vars[0].item.name, "Hero Portrait");
    assert_eq!(queued_vars[0].variation_index, Some((1, 2)));
    assert_eq!(queued_vars[1].variation_index, Some((2, 2)));

    // Simulate ItemDone for variation #1 with seed 777111.
    let mut var1_item = queued_vars[0].item.clone();
    var1_item.id = queued_vars[0].id.clone();
    var1_item.tuning.seed = 777111;
    std::fs::write(dir.join(&var1_item.output_path), b"PNG1").unwrap();
    state
        .active_queue_source_map
        .insert(queued_vars[0].id.clone(), "img-hero".to_owned());
    state.active_variation_runs.insert(
        "img-hero".to_owned(),
        crate::ActiveVariationRun {
            base_work_item_id: "img-hero".to_owned(),
            base_work_item_name: "Hero Portrait".to_owned(),
            total: 2,
            completed: 0,
            failed: 0,
            step_indices: BTreeMap::from([(queued_vars[0].id.clone(), 1)]),
            completed_step_ids: std::collections::BTreeSet::new(),
            current_variation: Some(1),
        },
    );
    state.apply_event(AppEvent::QueueEvent {
        project_root: dir.clone(),
        event: crate::worker::QueueRunEvent::ItemDone {
            work_item_id: queued_vars[0].id.clone(),
            output_path: var1_item.output_path.clone(),
            size_bytes: 4,
            skipped: false,
            elapsed_ms: 500,
            produced_item: Box::new(var1_item.clone()),
            upstream_items: Vec::new(),
            provenance_blobs: Vec::new(),
        },
    });
    let rec = state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .output_history[0]
        .clone();
    assert_eq!(rec.display_name, "Hero Portrait · seed 777111");
    assert_eq!(rec.work_item_name, "Hero Portrait");
    assert_eq!(rec.work_item_snapshot.name, "Hero Portrait");

    // Restore from that variation output -> clean `(restored)` name, NOT `(seed 777111)`!
    state.restore_work_item_from_output(rec.id.clone());
    let restored = state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .last()
        .unwrap()
        .clone();
    assert_eq!(restored.name, "Hero Portrait (restored)");

    // Enqueue variations on the restored item -> clean base name, zero stacked `(seed ...)`!
    state.enqueue_variations(restored.id.clone(), 1);
    let next_var = state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .queued_items
        .last()
        .unwrap();
    assert_eq!(next_var.item.name, "Hero Portrait");
    assert!(!next_var.item.name.contains("(seed "));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn headless_assets_and_outputs_folders_drag_drop_rename_keyboard_and_delete_modal() {
    use crate::project::{OrganizedEntry, TreeSectionKind};
    use rune::Mods;

    let dir = std::env::temp_dir().join(format!("ligma-folders-ui-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut handle = Project::create(&dir, "Folders UI").unwrap();
    std::fs::write(dir.join("assets/a.png"), b"AAAA").unwrap();
    std::fs::write(dir.join("assets/b.png"), b"BBBB").unwrap();
    std::fs::write(dir.join("outputs/o1.png"), b"OUT1").unwrap();
    std::fs::write(dir.join("outputs/o2.png"), b"OUT2").unwrap();

    let mut wi = WorkItem::new_image("wi-1", "Hero Shot");
    wi.output_path = "outputs/o1.png".to_owned();
    handle.project.work_items.push(wi.clone());
    let rec2 = handle
        .project
        .record_output("outputs/o2.png".to_owned(), 4, wi.clone(), Vec::new());
    let rec1 = handle
        .project
        .record_output("outputs/o1.png".to_owned(), 4, wi, Vec::new());

    let mut files = ProjectFilesSnapshot {
        assets: vec!["assets/a.png".to_owned(), "assets/b.png".to_owned()],
        outputs: vec!["outputs/o1.png".to_owned(), "outputs/o2.png".to_owned()],
        ..ProjectFilesSnapshot::default()
    };
    files.file_sizes.insert("assets/a.png".to_owned(), 4);
    files.file_sizes.insert("assets/b.png".to_owned(), 4);
    files.file_sizes.insert("outputs/o1.png".to_owned(), 4);
    files.file_sizes.insert("outputs/o2.png".to_owned(), 4);

    let st = State {
        active_project: Some(handle),
        project_files: files,
        workspace_editor_split_frac: 0.78,
        ..State::default()
    };
    let mut rt = Runtime::new(
        st,
        view,
        (1200.0, 1400.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt.frame(0.0);

    // 1. Click `+ Folder` in Assets -> creates folder and enters focused inline rename immediately.
    let settle = |rt: &mut Runtime<State>| {
        for _ in 0..25 {
            rt.frame(0.02);
        }
    };
    let real_click = |rt: &mut Runtime<State>, key: &str| {
        let (x, y) = rt
            .find(key)
            .unwrap_or_else(|| panic!("expected element '{key}' to exist"));
        rt.pointer_down(x, y);
        rt.frame(0.016);
        rt.pointer_up(x, y);
        rt.frame(0.016);
    };
    real_click(&mut rt, "assets-new-folder-btn");
    settle(&mut rt);
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .assets_tree
            .folders
            .len(),
        1
    );
    let af_id = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .assets_tree
        .folders[0]
        .id
        .clone();
    assert!(
        rt.find(&format!("tree-asset-folder-rename-input-{af_id}"))
            .is_some()
    );
    rt.state.rename_edit.text = "Characters".to_owned();
    real_click(&mut rt, &format!("tree-asset-folder-rename-ok-{af_id}"));
    settle(&mut rt);
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .assets_tree
            .folder(&af_id)
            .unwrap()
            .name,
        "Characters"
    );

    // 2. Create nested subfolder inside `Characters` via right-click -> New Subfolder.
    let (fx, fy) = rt.find(&format!("tree-asset-folder-{af_id}")).unwrap();
    rt.secondary_down(fx, fy);
    rt.frame(0.016);
    rt.secondary_up(fx, fy);
    rt.frame(0.016);
    real_click(&mut rt, "ctx-folder-new-subfolder");
    settle(&mut rt);
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .assets_tree
            .folders
            .len(),
        2
    );
    let sub_id = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .assets_tree
        .folders[1]
        .id
        .clone();
    rt.state.rename_edit.text = "Portraits".to_owned();
    real_click(&mut rt, &format!("tree-asset-folder-rename-ok-{sub_id}"));
    settle(&mut rt);

    // 3. Move asset into nested subfolder & rename Asset display name (editor title says "Asset — ...").
    rt.state.move_dragged_entry_into_folder(
        TreeSectionKind::Assets,
        &crate::LigmaDragItem::Asset {
            rel_path: "assets/a.png".to_owned(),
        },
        Some(&sub_id),
    );
    rt.state
        .begin_rename_asset("assets/a.png".to_owned(), false);
    rt.state.rename_edit.text = "Main Face Ref".to_owned();
    rt.state.commit_active_rename();
    settle(&mut rt);
    real_click(&mut rt, "tree-asset-assets/a.png");
    settle(&mut rt);
    assert_eq!(
        rt.state.tree_selection,
        TreeSelection::AssetFile("assets/a.png".to_owned())
    );
    assert_eq!(
        rt.state
            .tree_selection
            .title(rt.state.active_project.as_ref().map(|h| &h.project)),
        "Asset — Main Face Ref"
    );

    // 4. Dragging Asset onto Work Item STILL attaches it as a reference (zero conflict!).
    rt.state.attach_dropped_item_to_work_item(
        "wi-1",
        &crate::LigmaDragItem::Asset {
            rel_path: "assets/b.png".to_owned(),
        },
    );
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .inputs
            .len(),
        1
    );

    // 5. Outputs folder + Shift+Down keyboard reordering.
    real_click(&mut rt, "outputs-new-folder-btn");
    settle(&mut rt);
    let of_id = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .outputs_tree
        .folders[0]
        .id
        .clone();
    rt.state.rename_edit.text = "Finals".to_owned();
    real_click(&mut rt, &format!("tree-output-folder-rename-ok-{of_id}"));
    settle(&mut rt);

    // Focus rec1 in outputs and press Shift+Down to reorder below rec2.
    real_click(&mut rt, &format!("tree-output-{}", rec1.id));
    rt.key(rune::KeyEvent {
        key: rune::Key::Down,
        mods: Mods {
            shift: true,
            ..Mods::default()
        },
    });
    settle(&mut rt);
    let root_out = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .outputs_tree
        .children
        .get("")
        .unwrap();
    let p1 = root_out
        .iter()
        .position(|e| {
            e == &OrganizedEntry::Item {
                key: rec1.id.clone(),
            }
        })
        .unwrap();
    let p2 = root_out
        .iter()
        .position(|e| {
            e == &OrganizedEntry::Item {
                key: rec2.id.clone(),
            }
        })
        .unwrap();
    assert!(p1 > p2, "Shift+Down should move rec1 after rec2");

    // 6. Deleting an empty folder happens immediately (no modal); deleting a non-empty folder
    //    opens `delete_folder_confirm_modal` and `Delete Folder Only` lifts items safely!
    real_click(&mut rt, &format!("tree-output-folder-del-{of_id}"));
    settle(&mut rt);
    assert!(rt.state.delete_folder_confirm.is_none());
    assert!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .outputs_tree
            .folder(&of_id)
            .is_none()
    );

    real_click(&mut rt, &format!("tree-asset-folder-del-{sub_id}"));
    settle(&mut rt);
    assert!(rt.state.delete_folder_confirm.is_some());
    assert!(rt.find("delete-folder-confirm-modal").is_some());
    real_click(&mut rt, "delete-folder-keep-items");
    settle(&mut rt);
    assert!(rt.state.delete_folder_confirm.is_none());
    assert!(dir.join("assets/a.png").is_file());
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .assets_tree
            .parent_of_entry(&OrganizedEntry::Item {
                key: "assets/a.png".to_owned()
            }),
        Some(af_id.clone())
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn project_switch_during_active_remote_job_does_not_duplicate_or_fail() {
    use crate::config::RememberedServer;
    use crate::network::protocol::{PendingRemoteJob, upsert_pending_remote_job};
    use crate::queue::WorkItemRunState;
    use std::sync::Arc;

    let base =
        std::env::temp_dir().join(format!("ligma-proj-switch-remote-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let dir_a = base.join("proj-a");
    let dir_b = base.join("proj-b");
    let mut handle_a = Project::create(&dir_a, "Project A").unwrap();
    let handle_b = Project::create(&dir_b, "Project B").unwrap();

    let mut wi_a = WorkItem::new_image("img-a", "Hero A");
    wi_a.output_path = "outputs/hero-a.png".to_owned();
    handle_a.project.work_items.push(wi_a.clone());
    handle_a.project.system.execution_server_id = Some("srv-lan".to_owned());
    handle_a.project.save(&dir_a).unwrap();
    handle_b.project.save(&dir_b).unwrap();

    let mut state = State {
        config_path: base.join("config.json"),
        ..State::default()
    };
    state.config.upsert_remembered_server(RememberedServer {
        id: "srv-lan".to_owned(),
        name: "Desktop RTX".to_owned(),
        host: "127.0.0.1".to_owned(),
        port: 47820,
        last_gpu_summary: "RTX 3080 Ti".to_owned(),
        auth_token: Some("tok".to_owned()),
    });
    state.remote_server_states.insert(
        "srv-lan".to_owned(),
        crate::RemoteServerState::Connected(Box::new(ServerInfo {
            server_id: "srv-lan".to_owned(),
            server_name: "Desktop RTX".to_owned(),
            hostname: "desktop".to_owned(),
            app_version: "0.1.0".to_owned(),
            port: 47820,
            hardware: HardwareProfile::default(),
            deps: DependencyReport::default(),
            cached_models: vec![CachedModel {
                repo_id: wi_a.model_id.clone(),
                category: ModelCategory::ImageGeneration,
                size_bytes: 1_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(ModelAdapter::Flux2KleinKv),
                supported_categories: vec![ModelCategory::ImageGeneration],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            }],
            queue: Vec::new(),
        })),
    );
    state.activate_project(handle_a.clone(), "Opened");
    state.enqueue_work_item(0);
    let q_id = state.active_project.as_ref().unwrap().project.queued_items[0]
        .id
        .clone();
    let queued = state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .queued_items
        .clone();
    state.execute_queued_items(queued, true);
    assert_eq!(state.active_remote_jobs.len(), 1);
    assert_eq!(state.remote_queue.len(), 1);
    let runner_id = state.active_remote_jobs[0].runner_id.clone();
    assert!(runner_id.starts_with("client-remote-"));
    let submitted_steps = state.active_remote_jobs[0].steps.clone();

    // Simulate POST /api/v1/jobs succeeding and persisting server job ID `remote-0001`.
    let pending = PendingRemoteJob {
        job_id: "remote-0001".to_owned(),
        server_id: "srv-lan".to_owned(),
        server_name: "Desktop RTX".to_owned(),
        host: "127.0.0.1".to_owned(),
        port: 47820,
        auth_token: Some("tok".to_owned()),
        project_name: "Project A".to_owned(),
        steps: submitted_steps.clone(),
        downloaded_keys: Vec::new(),
        downloaded_local_paths: BTreeMap::new(),
        submitted_at_unix: 1,
        target_output_folder_id: None,
    };
    upsert_pending_remote_job(&dir_a, &pending).unwrap();

    // Enable a dummy waker so `maybe_reattach_pending_remote_job` runs its dedup logic!
    state.waker = Some(Arc::new(|| {}));

    // 1. Switch A -> B -> A even BEFORE `RemoteJobAssigned` arrives (tests step-overlap dedup!).
    state.activate_project(handle_b.clone(), "Opened");
    assert!(state.active_queue_source_map.contains_key(&q_id));
    assert!(state.active_queue_snapshots.contains_key(&q_id));
    let reloaded_a = Project::load(&dir_a).unwrap();
    state.activate_project(reloaded_a.clone(), "Opened");
    assert_eq!(
        state.active_remote_jobs.len(),
        1,
        "switching back before RemoteJobAssigned must NOT duplicate the active remote job"
    );
    assert_eq!(
        state.remote_queue.len(),
        1,
        "remote_queue must NOT duplicate items when switching back to Project A"
    );
    assert!(
        matches!(
            state.work_item_states.get("img-a"),
            Some(crate::queue::WorkItemRunState::Running { .. } | WorkItemRunState::Queued)
        ),
        "work item status badge must be restored on switching back to Project A"
    );

    // 2. Deliver `RemoteJobAssigned`, switch A -> B -> A again, and verify zero duplication.
    state.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir_a.clone(),
        runner_id: runner_id.clone(),
        event: QueueRunEvent::RemoteJobAssigned {
            server_job_id: "remote-0001".to_owned(),
        },
    });
    assert_eq!(
        state.active_remote_jobs[0].server_job_id.as_deref(),
        Some("remote-0001")
    );
    state.activate_project(handle_b, "Opened");
    state.activate_project(reloaded_a, "Opened");
    assert_eq!(state.active_remote_jobs.len(), 1);
    assert_eq!(state.remote_queue.len(), 1);

    // 3. Complete the item cleanly -> zero failed items, canonical ID normalized in output_history!
    let mut produced = submitted_steps[0].item.clone();
    produced.output_path = "outputs/hero-a.png".to_owned();
    std::fs::write(dir_a.join("outputs/hero-a.png"), b"PNG").unwrap();
    state.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir_a.clone(),
        runner_id: runner_id.clone(),
        event: QueueRunEvent::ItemDone {
            work_item_id: q_id.clone(),
            output_path: "outputs/hero-a.png".to_owned(),
            size_bytes: 3,
            skipped: false,
            elapsed_ms: 900,
            produced_item: Box::new(produced),
            upstream_items: Vec::new(),
            provenance_blobs: Vec::new(),
        },
    });
    state.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir_a.clone(),
        runner_id,
        event: QueueRunEvent::QueueFinished {
            completed: 1,
            failed: 0,
        },
    });
    assert_eq!(state.remote_queue.len(), 1);
    assert_eq!(state.remote_queue[0].completed_items, 1);
    assert_eq!(state.remote_queue[0].failed_items, 0);
    assert!(state.work_item_reports.is_empty());
    assert!(state.active_remote_jobs.is_empty());
    let hist = &state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .output_history;
    assert_eq!(hist.len(), 1);
    assert_eq!(
        hist[0].work_item_snapshot.id, "img-a",
        "preserved active_queue_source_map must normalize QueuedWorkItem::id back to canonical img-a"
    );

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn activate_project_never_flushes_outgoing_editor_into_incoming_shared_id() {
    let base = std::env::temp_dir().join(format!("ligma-switch-iso-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let dir_a = base.join("proj-a");
    let dir_b = base.join("proj-b");

    let mut ha = Project::create(&dir_a, "Project A").unwrap();
    let mut wi_a = WorkItem::new_image("shared-1", "Shot A");
    wi_a.prompt = "Prompt A".to_owned();
    ha.project.work_items.push(wi_a);
    ha.project.save(&dir_a).unwrap();

    let mut hb = Project::create(&dir_b, "Project B").unwrap();
    let mut wi_b = WorkItem::new_image("shared-1", "Shot B");
    wi_b.prompt = "Original Prompt B".to_owned();
    hb.project.work_items.push(wi_b);
    hb.project.save(&dir_b).unwrap();

    let mut state = State::default();
    state.activate_project(ha, "Opened");
    state.select_tree_node(TreeSelection::WorkItemPrompt("shared-1".to_owned()));
    state.editor_text = TextEdit::new("Dirty Prompt A");

    state.activate_project(hb, "Opened");
    assert_eq!(
        state.active_project.as_ref().unwrap().project.work_items[0].prompt,
        "Original Prompt B",
        "switching projects must never flush Project A's editor into Project B's matching work item ID"
    );
    let reloaded_b = Project::load(&dir_b).unwrap();
    assert_eq!(reloaded_b.project.work_items[0].prompt, "Original Prompt B");

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn clear_deferred_dependents_is_transitive_across_chains() {
    let mut state = State::default();
    let mut p = Project::new("Chain");
    let mk = |id: &str, dep: Option<(&str, &str)>| {
        let mut wi = WorkItem::new_image(id, id);
        let mut linked = BTreeMap::new();
        if let Some((src, qid)) = dep {
            wi.inputs.push(WorkInput::WorkItemOutput {
                work_item_id: src.to_owned(),
                role: crate::project::InputRole::Reference,
            });
            linked.insert(src.to_owned(), qid.to_owned());
        }
        crate::project::QueuedWorkItem {
            id: format!("q-{id}"),
            source_work_item_id: id.to_owned(),
            item: wi,
            upstream_snapshots: Vec::new(),
            linked_queue_deps: linked,
            variation_of: None,
            variation_batch_id: None,
            variation_index: None,
            character_shot_id: None,
        }
    };
    p.queued_items.push(mk("1", None));
    p.queued_items.push(mk("2", Some(("1", "q-1"))));
    p.queued_items.push(mk("3", Some(("2", "q-2"))));
    state.active_project = Some(ProjectHandle {
        root: PathBuf::from("/tmp/ligma-chain-test"),
        project: p,
    });
    state.deferred_lan_queue_ids.insert("q-2".to_owned());
    state.deferred_lan_queue_ids.insert("q-3".to_owned());

    let aborted: std::collections::BTreeSet<String> = ["q-1".to_owned()].into_iter().collect();
    state.clear_deferred_dependents_of(&aborted);
    assert!(
        state.deferred_lan_queue_ids.is_empty(),
        "both direct (q-2) and transitive (q-3) deferred dependents must be cleared"
    );
}

#[test]
fn project_switch_preserves_local_queue_and_persists_background_item_done() {
    use crate::queue::WorkItemRunState;
    use std::collections::BTreeSet;

    let base = std::env::temp_dir().join(format!("ligma-proj-switch-local-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    let dir_a = base.join("proj-a");
    let dir_b = base.join("proj-b");
    let mut handle_a = Project::create(&dir_a, "Project A").unwrap();
    let mut handle_b = Project::create(&dir_b, "Project B").unwrap();

    let mut wi_a = WorkItem::new_image("img-1", "Sunset Shot");
    wi_a.output_path = "outputs/sunset.png".to_owned();
    handle_a.project.work_items.push(wi_a.clone());
    handle_a.project.save(&dir_a).unwrap();

    let wi_b = WorkItem::new_image("img-1", "Different Project Shot");
    handle_b.project.work_items.push(wi_b);
    handle_b.project.save(&dir_b).unwrap();

    let mut state = State::default();
    state.activate_project(handle_a.clone(), "Opened");
    let q_vars = state
        .active_project
        .as_mut()
        .unwrap()
        .project
        .enqueue_variations_with_active("img-1", &[424242, 434343], None, &BTreeMap::new())
        .unwrap();
    let var_step_1 = q_vars[0].id.clone();
    let var_step_2 = q_vars[1].id.clone();
    let mut var_item_1 = wi_a.clone();
    var_item_1.id = var_step_1.clone();
    var_item_1.tuning.seed = 424242;
    var_item_1.output_path = "outputs/var-1.png".to_owned();
    std::fs::write(dir_a.join("outputs/var-1.png"), b"PNG1").unwrap();

    // Simulate active local variation run on Project A.
    state.queue_running = true;
    state.active_local_job_id = Some("local-0001".to_owned());
    state.active_local_project_root = Some(dir_a.clone());
    state
        .active_queue_source_map
        .insert(var_step_1.clone(), "img-1".to_owned());
    state
        .active_queue_source_map
        .insert(var_step_2.clone(), "img-1".to_owned());
    state.active_variation_runs.insert(
        "img-1".to_owned(),
        crate::ActiveVariationRun {
            base_work_item_id: "img-1".to_owned(),
            base_work_item_name: "Sunset Shot".to_owned(),
            total: 2,
            completed: 0,
            failed: 0,
            step_indices: BTreeMap::from([(var_step_1.clone(), 1), (var_step_2.clone(), 2)]),
            completed_step_ids: BTreeSet::new(),
            current_variation: Some(1),
        },
    );

    // Switch to Project B while Project A's local queue is running!
    state.activate_project(handle_b.clone(), "Opened");
    assert!(
        state.active_variation_run_for_base("img-1").is_none(),
        "Project A's variation run must NOT bleed onto Project B's work item with the same ID"
    );
    assert!(!state.active_variation_runs.is_empty());
    assert_eq!(
        state.active_local_project_root.as_deref(),
        Some(dir_a.as_path())
    );

    // Stale ProjectFilesScanned from Project A must be ignored while Project B is open.
    let stale_scan = ProjectFilesSnapshot {
        outputs: vec!["outputs/var-1.png".to_owned()],
        ..ProjectFilesSnapshot::default()
    };
    assert!(!state.apply_event(AppEvent::ProjectFilesScanned {
        project_root: dir_a.clone(),
        snapshot: stale_scan,
    }));
    assert!(state.project_files.outputs.is_empty());

    // Variation 1 finishes in background while Project B is open -> must persist to Project A on disk
    // without touching Project B!
    state.apply_event(AppEvent::QueueEvent {
        project_root: dir_a.clone(),
        event: QueueRunEvent::ItemDone {
            work_item_id: var_step_1.clone(),
            output_path: "outputs/var-1.png".to_owned(),
            size_bytes: 4,
            skipped: false,
            elapsed_ms: 500,
            produced_item: Box::new(var_item_1),
            upstream_items: Vec::new(),
            provenance_blobs: Vec::new(),
        },
    });
    assert!(
        state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .output_history
            .is_empty(),
        "Project B must stay completely untouched by Project A's background ItemDone"
    );
    assert_eq!(
        state.active_variation_runs.get("img-1").unwrap().completed,
        1
    );

    // Switching back to Project A loads the persisted OutputRecord with clean display name & canonical ID!
    let reloaded_a = Project::load(&dir_a).unwrap();
    assert_eq!(reloaded_a.project.output_history.len(), 1);
    assert_eq!(
        reloaded_a.project.output_history[0].work_item_snapshot.id,
        "img-1"
    );
    assert_eq!(
        reloaded_a
            .project
            .output_display_name(&reloaded_a.project.output_history[0]),
        "Sunset Shot · seed 424242"
    );

    // Dirty edits in Project B's prompt editor flush and persist before opening Project A.
    state.editor_text = TextEdit::new("Edited prompt B");
    state.project_dirty = true;
    state.spawn_open_project(dir_a.clone());
    assert!(!state.project_dirty);
    let reloaded_b = Project::load(&dir_b).unwrap();
    assert_eq!(reloaded_b.project.work_items[0].prompt, "Edited prompt B");

    // Re-opening the already-active project is a safe no-op.
    state.activate_project(reloaded_a, "Opened");
    state.spawn_open_project(dir_a.clone());
    assert!(state.status_text.contains("Project already open"));
    assert!(matches!(
        state.work_item_states.get("img-1"),
        None | Some(
            WorkItemRunState::Idle
                | WorkItemRunState::Queued
                | crate::queue::WorkItemRunState::Running { .. }
        )
    ));

    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn wrapped_notes_and_empty_hints_stay_within_container_bounds() {
    let mut state = State::default();
    let mut handle = ProjectHandle {
        root: PathBuf::from("/tmp/ligma-wrap-bounds-test"),
        project: Project::new("Wrap Bounds Test"),
    };
    handle.project.system.execution_server_id = Some("lan-gpu-1".to_owned());
    state
        .config
        .remembered_servers
        .push(crate::config::RememberedServer {
            id: "lan-gpu-1".to_owned(),
            name: "Studio RTX Workstation".to_owned(),
            host: "192.168.1.50".to_owned(),
            port: 47820,
            last_gpu_summary: "RTX 4090".to_owned(),
            auth_token: Some("tok".to_owned()),
        });
    state.active_project = Some(handle);
    state.active_menu = Some(MenuTab::HuggingFace);

    let mut rt = Runtime::new(
        state,
        view,
        (1000.0, 720.0),
        Env {
            system_dark: true,
            scale: 2.0,
        },
    );
    rt.frame(0.0);

    // 1. HF remote-cache note wraps cleanly inside its padded card (multiple lines, not overflowing).
    let (note_r, _) = rt
        .presented("hf-remote-cache-note")
        .expect("hf-remote-cache-note present");
    let (cache_r, _) = rt
        .presented("hf-cache-section")
        .expect("hf-cache-section present");
    assert!(
        note_r[2] <= cache_r[2] + 1.0,
        "hf-remote-cache-note width {} exceeded hf-cache-section width {}",
        note_r[2],
        cache_r[2]
    );
    assert!(
        note_r[3] >= 34.0,
        "hf-remote-cache-note should wrap onto multiple lines (got h={})",
        note_r[3]
    );

    // 2. Empty Assets & Outputs hints wrap cleanly inside their workspace tree cards.
    let (assets_hint_r, _) = rt
        .presented("assets-empty-hint")
        .expect("assets-empty-hint present");
    let (assets_sec_r, _) = rt
        .presented("section-assets")
        .expect("section-assets present");
    assert!(
        assets_hint_r[2] <= assets_sec_r[2] + 1.0 && assets_hint_r[3] >= 28.0,
        "assets-empty-hint must wrap inside section-assets: hint={assets_hint_r:?}, sec={assets_sec_r:?}"
    );

    let (outputs_hint_r, _) = rt
        .presented("outputs-empty-hint")
        .expect("outputs-empty-hint present");
    let (outputs_sec_r, _) = rt
        .presented("section-outputs")
        .expect("section-outputs present");
    assert!(
        outputs_hint_r[2] <= outputs_sec_r[2] + 1.0 && outputs_hint_r[3] >= 28.0,
        "outputs-empty-hint must wrap inside section-outputs: hint={outputs_hint_r:?}, sec={outputs_sec_r:?}"
    );
}

#[test]
fn video_post_process_dropdown_tuning_presets_codec_sync_and_context_menu_work() {
    let dir = std::env::temp_dir().join(format!("ligma-pp-ui-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut handle = Project::create(&dir, "PostProcess UI").unwrap();
    let mut vid = WorkItem::new_video("vid-1", "Video 1");
    vid.model_id.clear();
    vid.output_path = "outputs/video-1.mp4".to_owned();
    handle.project.work_items.push(vid);

    let mut init_state = State {
        active_project: Some(handle),
        ..State::default()
    };
    init_state.expanded_items.insert("vid-1".to_owned());
    init_state.select_tree_node(TreeSelection::WorkItemPrompt("vid-1".to_owned()));

    let mut rt = Runtime::new(
        init_state,
        view,
        (1280.0, 1080.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt.frame(0.0);

    // Selecting Video Post-Process (index 0) works with zero cached models, hides Prompt,
    // and redirects selection straight to Post-Process Tuning.
    rt.click("dd-wi-model-0");
    rt.click("dd-opt-wi-model-0-0");
    let wi = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
    assert!(wi.is_video_post_process());
    assert_eq!(wi.badge(), "POST");
    assert_eq!(
        rt.state.tree_selection,
        TreeSelection::WorkItemConfig("vid-1".to_owned())
    );
    assert!(rt.find("tree-wi-0-prompt").is_none());
    assert!(rt.find("simple-post-process-config-vid-1").is_some());
    assert!(rt.find("pp-summary-banner").is_some());

    // Collapse Upscaling & VFI sections so Encoding & Audio comes into view, then switch
    // codec to ProRes and verify output path extension auto-syncs to `.mov`.
    rt.state.expanded_post_process_sections.clear();
    rt.state
        .expanded_post_process_sections
        .insert("encoding".to_owned());
    rt.state.workspace_editor_split_frac = 0.25;
    rt.frame(0.0);
    rt.click("dd-pp-codec");
    rt.click("dd-opt-pp-codec-2");
    let wi_after_codec = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
    assert_eq!(
        wi_after_codec.tuning.post_process.encoding.codec,
        crate::project::VideoCodec::ProRes422Hq
    );
    assert_eq!(wi_after_codec.output_path, "outputs/video-1.mov");

    // 1-click Post-Process creation helper creates a pre-wired POST work item.
    rt.state
        .create_post_process_work_item_for_asset("assets/clip.mp4".to_owned());
    rt.frame(0.0);
    let items = &rt.state.active_project.as_ref().unwrap().project.work_items;
    assert_eq!(items.len(), 2);
    assert!(items[1].is_video_post_process());
    assert_eq!(items[1].inputs.len(), 1);
    assert_eq!(items[1].inputs[0].role(), InputRole::VideoClip);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn video_post_process_review_ui_section_toggles_preset_sync_lut_and_idle_poll() {
    use crate::project::{PostProcessPreset, VideoCodec, VideoQualityPreset};

    let dir = std::env::temp_dir().join(format!("ligma-pp-ui-review-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut handle = Project::create(&dir, "PostProcess Review UI").unwrap();
    let pp_wi = WorkItem::new_video_post_process("post-1", "Post 1");
    handle.project.work_items.push(pp_wi);

    let mut init_state = State {
        active_project: Some(handle),
        ..State::default()
    };
    init_state.expanded_items.insert("post-1".to_owned());
    init_state.select_tree_node(TreeSelection::WorkItemConfig("post-1".to_owned()));
    init_state.workspace_editor_split_frac = 0.22;

    let mut rt = Runtime::new(
        init_state,
        view,
        (1280.0, 1080.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt.frame(0.0);

    // 1. Clicking section toggle collapses & re-expands `upscale` cleanly.
    assert!(rt.state.expanded_post_process_sections.contains("upscale"));
    rt.click("pp-sec-toggle-upscale");
    assert!(!rt.state.expanded_post_process_sections.contains("upscale"));
    rt.click("pp-sec-toggle-upscale");
    assert!(rt.state.expanded_post_process_sections.contains("upscale"));

    // 2. Switching encoding codec to VP9 flips preset -> Custom and updates CRF to VP9 default (28).
    rt.state.expanded_post_process_sections.clear();
    rt.state
        .expanded_post_process_sections
        .insert("encoding".to_owned());
    rt.frame(0.0);
    rt.click("dd-pp-codec");
    rt.click("dd-opt-pp-codec-3"); // VP9
    let wi = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
    assert_eq!(wi.tuning.post_process.encoding.codec, VideoCodec::Vp9);
    assert_eq!(wi.tuning.post_process.encoding.crf, 28);
    assert_eq!(wi.tuning.post_process.preset, PostProcessPreset::Custom);
    assert_eq!(wi.output_path, "outputs/post-1.webm");

    // Switching back to H.264 restores High Quality CRF 18 and automatically matches recipe again!
    rt.click("dd-pp-codec");
    rt.click("dd-opt-pp-codec-0"); // H.264
    let wi = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
    assert_eq!(wi.tuning.post_process.encoding.codec, VideoCodec::H264);
    assert_eq!(
        wi.tuning.post_process.encoding.quality,
        VideoQualityPreset::HighQuality
    );
    assert_eq!(wi.tuning.post_process.encoding.crf, 18);
    assert_eq!(
        wi.tuning.post_process.preset,
        PostProcessPreset::RealisticCinemaUpscale
    );

    // 3. Dropping a PNG onto VPP is rejected; dropping MP4/MOV clips appends them in order
    //    so multi-clip post-processing can stitch & transition them before upscaling/encoding.
    rt.state.attach_dropped_item_to_work_item(
        "post-1",
        &crate::LigmaDragItem::Asset {
            rel_path: "assets/photo.png".to_owned(),
        },
    );
    assert!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .inputs
            .is_empty()
    );
    assert!(rt.state.status_text.contains("only accepts video"));

    rt.state.attach_dropped_item_to_work_item(
        "post-1",
        &crate::LigmaDragItem::Asset {
            rel_path: "assets/clip1.mp4".to_owned(),
        },
    );
    rt.state.attach_dropped_item_to_work_item(
        "post-1",
        &crate::LigmaDragItem::Asset {
            rel_path: "assets/clip2.mov".to_owned(),
        },
    );
    let wi = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
    assert_eq!(wi.inputs.len(), 2);
    assert!(matches!(
        &wi.inputs[0],
        WorkInput::AssetFile { path, .. } if path.ends_with("clip1.mp4")
    ));
    assert!(matches!(
        &wi.inputs[1],
        WorkInput::AssetFile { path, .. } if path.ends_with("clip2.mov")
    ));

    // 4. Async AssetImported for VPP keeps WorkItemConfig selected (does not jump to WorkItemInput).
    rt.state.apply_event(AppEvent::AssetImported {
        project_root: dir.clone(),
        work_item_id: Some("post-1".to_owned()),
        is_audio: false,
        target_folder_id: None,
        result: Ok(vec!["assets/imported.mp4".to_owned()]),
    });
    assert_eq!(
        rt.state.tree_selection,
        TreeSelection::WorkItemConfig("post-1".to_owned())
    );

    // 5. Async LutImported attaches LUT & flips preset -> Custom; stale project_root is ignored.
    rt.state.apply_event(AppEvent::LutImported {
        project_root: dir.join("other-project"),
        work_item_id: "post-1".to_owned(),
        result: Ok("assets/stale.cube".to_owned()),
    });
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .post_process
            .polish
            .lut_path,
        None
    );
    rt.state.apply_event(AppEvent::LutImported {
        project_root: dir.clone(),
        work_item_id: "post-1".to_owned(),
        result: Ok("assets/film.cube".to_owned()),
    });
    let wi = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
    assert_eq!(
        wi.tuning.post_process.polish.lut_path.as_deref(),
        Some("assets/film.cube")
    );
    assert_eq!(wi.tuning.post_process.preset, PostProcessPreset::Custom);

    // 6. Idle poll remains completely quiet after settling (no live-editor or media churn).
    rt.frame(0.0);
    assert!(
        !rt.state.sync_live_editor_state() && !rt.state.poll_media_player(0.016),
        "VPP idle poll must remain quiet"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn working_queue_renders_kill_item_and_waiting_item_cancel_controls_for_active_batch() {
    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let mut proj = Project::new("Wan Batch");
    proj.work_items
        .push(WorkItem::new_video("vid-1", "Wan Clip 1"));
    proj.work_items
        .push(WorkItem::new_video("vid-2", "Wan Clip 2"));

    let mut state = State {
        active_project: Some(ProjectHandle {
            root: PathBuf::from("/workspace/wan-batch"),
            project: proj,
        }),
        queue_running: true,
        ..State::default()
    };
    state
        .coordinator_queue
        .push(crate::network::QueuedJobSummary {
            job_id: "local-0001".to_owned(),
            owner: crate::network::JobOwner::Local,
            project_name: "Wan Batch".to_owned(),
            phase: crate::network::JobPhase::Running,
            total_items: 2,
            completed_items: 0,
            failed_items: 0,
            active_item_name: Some("Wan Clip 1".to_owned()),
            active_message: "Wan 2.2 step 8/30".to_owned(),
            active_step: 8,
            active_total: 30,
            items: vec![
                crate::network::QueuedJobItemSummary {
                    item_id: "vid-1".to_owned(),
                    source_work_item_id: Some("vid-1".to_owned()),
                    is_variation: false,
                    name: "Wan Clip 1".to_owned(),
                    kind_badge: "VID".to_owned(),
                    subtitle: "Wan2.2-I2V-A14B-GGUF".to_owned(),
                    state: crate::queue::WorkItemRunState::Running {
                        step: 8,
                        total: 30,
                        message: "Wan 2.2 step 8/30".to_owned(),
                    },
                    output_path: None,
                    elapsed_ms: None,
                    finish_seq: 0,
                    dismissed: false,
                },
                crate::network::QueuedJobItemSummary {
                    item_id: "vid-2".to_owned(),
                    source_work_item_id: Some("vid-2".to_owned()),
                    is_variation: false,
                    name: "Wan Clip 2".to_owned(),
                    kind_badge: "VID".to_owned(),
                    subtitle: "Wan2.2-I2V-A14B-GGUF".to_owned(),
                    state: crate::queue::WorkItemRunState::Queued,
                    output_path: None,
                    elapsed_ms: None,
                    finish_seq: 0,
                    dismissed: false,
                },
            ],
        });

    let mut rt = Runtime::new(state, view, (1440.0, 900.0), env);
    rt.frame(0.0);

    // Multi-item active batch exposes Kill Item, Stop All, and per-item waiting cancel (`x`).
    assert!(
        rt.find("queue-active-kill-item-0").is_some(),
        "Kill Item button must render for active multi-item batch"
    );
    assert!(
        rt.find("queue-active-cancel-0").is_some(),
        "Stop All button must render for active multi-item batch"
    );
    assert!(
        rt.find("queue-submitted-item-cancel-0").is_some(),
        "Waiting item cancel button must render for queued items inside an active batch"
    );
}

#[test]
fn multi_item_base_plus_variations_40_batch_reports_consistent_single_active_and_per_item_progress()
{
    use crate::RemoteServerState;
    use crate::network::{JobPhase, ServerInfo};
    use crate::queue::WorkItemRunState;
    use crate::worker::QueueRunEvent;

    let dir =
        std::env::temp_dir().join(format!("ligma-40-batch-state-audit-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut handle = Project::create(&dir, "40 Batch Audit").unwrap();

    // 4 work items matching the real-world scenario: 4 items x (1 base + 9 variations) = 40.
    let names = ["Image 1", "Image 1 (copy)", "Image 2", "Image 2 (copy)"];
    let ids = ["img-1", "img-1-copy", "img-2", "img-2-copy"];
    for (id, name) in ids.iter().zip(names.iter()) {
        let mut wi = WorkItem::new_image(*id, *name);
        wi.adapter = ModelAdapter::Mock;
        wi.model_id = "mock/flux2".to_owned();
        wi.expand_prompt = true;
        wi.output_path = format!("outputs/{id}.png");
        handle.project.work_items.push(wi);
    }

    let srv = crate::config::RememberedServer {
        id: "srv-studio".to_owned(),
        name: "studio-rtx".to_owned(),
        host: "192.168.1.99".to_owned(),
        port: 47820,
        last_gpu_summary: "RTX 4090".to_owned(),
        auth_token: None,
    };
    handle.project.system.execution_server_id = Some(srv.id.clone());

    let mut init = State::default();
    init.config.remembered_servers.push(srv.clone());
    init.remote_server_states.insert(
        srv.id.clone(),
        RemoteServerState::Connected(Box::new(ServerInfo {
            server_id: srv.id.clone(),
            server_name: srv.name.clone(),
            hostname: "studio-rtx".to_owned(),
            app_version: env!("CARGO_PKG_VERSION").to_owned(),
            port: srv.port,
            hardware: HardwareProfile::default(),
            deps: DependencyReport {
                checked: true,
                venv_exists: true,
                python_bin_used: "python3".to_owned(),
                items: Vec::new(),
            },
            cached_models: Vec::new(),
            queue: Vec::new(),
        })),
    );
    init.apply_event(AppEvent::ProjectOpened(Ok(handle)));

    // Enqueue 1 base + 9 variations for each of the 4 work items (40 total).
    for (idx, id) in ids.iter().enumerate() {
        init.enqueue_work_item(idx);
        init.enqueue_variations((*id).to_owned(), 9);
    }
    assert_eq!(
        init.active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .len(),
        40
    );

    // Submit the entire 40-item batch to the LAN server.
    init.spawn_run_queue();
    assert_eq!(init.remote_queue.len(), 1);
    assert_eq!(init.remote_queue[0].items.len(), 40);
    let runner_id = init.remote_queue[0].job_id.clone();

    // Every base work item must have its OWN 9-variation tracker (NEVER a single 36-var tracker!).
    assert_eq!(init.active_remote_jobs[0].variation_runs.len(), 4);
    for id in ids {
        let vr = init.active_remote_jobs[0]
            .variation_runs
            .get(id)
            .expect("each work item gets its own ActiveVariationRun");
        assert_eq!(vr.total, 9);
        assert_eq!(vr.base_work_item_id, id);
    }

    // Group step IDs by source work item (10 each: index 0 = base, 1..10 = variations).
    let steps_for = |src: &str, st: &State| -> Vec<String> {
        st.remote_queue[0]
            .items
            .iter()
            .filter(|it| it.source_work_item_id.as_deref() == Some(src))
            .map(|it| it.item_id.clone())
            .collect()
    };
    let s1 = steps_for("img-1", &init);
    let s1c = steps_for("img-1-copy", &init);
    let s2 = steps_for("img-2", &init);
    let s2c = steps_for("img-2-copy", &init);
    assert_eq!((s1.len(), s1c.len(), s2.len(), s2c.len()), (10, 10, 10, 10));

    // Simulate Phase 1 prompt expansion across multiple items:
    // ItemStatus -> ItemPromptExpanded -> ItemQueued must NEVER leave >1 item Running!
    init.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir.clone(),
        runner_id: runner_id.clone(),
        event: QueueRunEvent::BatchQueued {
            message: "Queued on studio-rtx".to_owned(),
        },
    });
    for step_id in [&s2[0], &s2c[0], &s1[0], &s1c[0]] {
        init.apply_event(AppEvent::RemoteQueueEvent {
            project_root: dir.clone(),
            runner_id: runner_id.clone(),
            event: QueueRunEvent::ItemStatus {
                work_item_id: step_id.clone(),
                message: "Expanding prompt with local LLM...".to_owned(),
            },
        });
        assert_eq!(
            init.remote_queue[0]
                .items
                .iter()
                .filter(|i| matches!(i.state, WorkItemRunState::Running { .. }))
                .count(),
            1,
            "at most 1 item may be Running during prompt expansion"
        );
        init.apply_event(AppEvent::RemoteQueueEvent {
            project_root: dir.clone(),
            runner_id: runner_id.clone(),
            event: QueueRunEvent::ItemPromptExpanded {
                work_item_id: step_id.clone(),
                expanded_prompt: "Expanded test prompt".to_owned(),
                expanded_negative_prompt: None,
            },
        });
        init.apply_event(AppEvent::RemoteQueueEvent {
            project_root: dir.clone(),
            runner_id: runner_id.clone(),
            event: QueueRunEvent::ItemQueued {
                work_item_id: step_id.clone(),
            },
        });
    }
    assert_eq!(
        init.remote_queue[0]
            .items
            .iter()
            .filter(|i| matches!(i.state, WorkItemRunState::Running { .. }))
            .count(),
        0,
        "after Phase 1 returns items to Queued, zero items should remain stuck in Running"
    );

    // Phase 2: complete Image 1's base snapshot (1 of 10), then start Image 1's var 1/9.
    let base1_item = init.active_project.as_ref().unwrap().project.work_items[0].clone();
    std::fs::write(dir.join("outputs/img-1.png"), b"PNG").unwrap();
    init.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir.clone(),
        runner_id: runner_id.clone(),
        event: QueueRunEvent::ItemDone {
            work_item_id: s1[0].clone(),
            output_path: "outputs/img-1.png".to_owned(),
            size_bytes: 3,
            skipped: false,
            elapsed_ms: 1500,
            produced_item: Box::new(base1_item.clone()),
            upstream_items: Vec::new(),
            provenance_blobs: Vec::new(),
        },
    });
    // Image 1 still has 9 variations queued -> MUST NOT say "done"!
    let b1_after_base = init.work_item_live_badge("img-1").unwrap();
    assert_eq!(b1_after_base.label, "1/10 queued");
    assert_ne!(b1_after_base.tone, crate::WorkItemBadgeTone::Success);

    // Now start Image 1's variation #1 at step 2/4.
    init.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir.clone(),
        runner_id: runner_id.clone(),
        event: QueueRunEvent::ItemProgress {
            work_item_id: s1[1].clone(),
            step: 2,
            total: 4,
            message: "Denoising".to_owned(),
        },
    });
    assert_eq!(
        init.work_item_live_badge("img-1").unwrap().label,
        "run 2/10 · 2/4"
    );
    assert_eq!(
        init.work_item_live_badge("img-1-copy").unwrap().label,
        "queued (10)"
    );
    assert_eq!(
        init.work_item_live_badge("img-2").unwrap().label,
        "queued (10)"
    );
    assert_eq!(
        init.work_item_live_badge("img-2-copy").unwrap().label,
        "queued (10)"
    );

    // Complete all remaining 9 variations of Image 1, fail 1 item of Image 2 (copy), cancel 1 item.
    for (k, step_id) in s1[1..].iter().enumerate() {
        let out_rel = format!("outputs/img-1-v{k}.png");
        std::fs::write(dir.join(&out_rel), b"PNG").unwrap();
        let mut prod = base1_item.clone();
        prod.id = step_id.clone();
        prod.output_path = out_rel.clone();
        init.apply_event(AppEvent::RemoteQueueEvent {
            project_root: dir.clone(),
            runner_id: runner_id.clone(),
            event: QueueRunEvent::ItemDone {
                work_item_id: step_id.clone(),
                output_path: out_rel,
                size_bytes: 3,
                skipped: false,
                elapsed_ms: 1200,
                produced_item: Box::new(prod),
                upstream_items: Vec::new(),
                provenance_blobs: Vec::new(),
            },
        });
    }
    init.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir.clone(),
        runner_id: runner_id.clone(),
        event: QueueRunEvent::ItemFailed {
            work_item_id: s2c[1].clone(),
            message: "Simulated OOM".to_owned(),
            report: crate::workspace::ExecutionReport {
                work_item_id: s2c[1].clone(),
                work_item_name: "Image 2 (copy)".to_owned(),
                stage: "Worker".to_owned(),
                summary: "Simulated OOM".to_owned(),
                details: "OOM details".to_owned(),
                exit_code: Some(1),
            },
        },
    });
    init.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir.clone(),
        runner_id: runner_id.clone(),
        event: QueueRunEvent::ItemCancelled {
            work_item_id: s2c[2].clone(),
            message: "Killed by user".to_owned(),
        },
    });
    init.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir.clone(),
        runner_id: runner_id.clone(),
        event: QueueRunEvent::ItemStatus {
            work_item_id: s2[0].clone(),
            message: "Loading pipeline components: 40% (2/5)".to_owned(),
        },
    });

    // Verify per-work-item badges:
    assert_eq!(
        init.work_item_live_badge("img-1").unwrap().label,
        "10/10 done"
    );
    assert_eq!(
        init.work_item_live_badge("img-1").unwrap().tone,
        crate::WorkItemBadgeTone::Success
    );
    assert_eq!(
        init.work_item_live_badge("img-2").unwrap().label,
        "run 1/10"
    );
    assert_eq!(
        init.work_item_live_badge("img-2-copy").unwrap().label,
        "0/10 · 1 err"
    );

    // Render UI and verify QUEUE header counts never lump failed/cancelled into "done"
    // and IN PROGRESS shows strictly 1 active item!
    let mut rt = Runtime::new(
        init,
        view,
        (1440.0, 960.0),
        Env {
            system_dark: true,
            scale: 2.0,
        },
    );
    rt.frame(0.0);
    let a11y = rt.accessibility_json().to_string();
    assert!(
        a11y.contains("IN PROGRESS (1)"),
        "expected exactly 1 active item, got: {a11y}"
    );
    assert!(
        a11y.contains("1 active · 27 queued · 10 done · 1 failed · 1 cancelled"),
        "QUEUE header must separate done, failed, and cancelled counts accurately"
    );
    assert!(a11y.contains("COMPLETED (10) · 1 failed · 1 cancelled"));
    assert!(rt.find("queue-active-item-0").is_some());
    assert!(rt.find("queue-active-item-1").is_none());

    // Finish the batch and click Clear Done -> clears terminal work_item_states and Retry Failed!
    rt.state.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir.clone(),
        runner_id,
        event: QueueRunEvent::QueueFinished {
            completed: 10,
            failed: 1,
        },
    });
    assert_eq!(rt.state.remote_queue[0].phase, JobPhase::Completed);
    rt.state.clear_finished_queue_and_reports();
    assert!(
        rt.state.work_item_states.is_empty(),
        "Clear Done must clear terminal work_item_states so stale done/failed badges vanish"
    );
    assert!(rt.state.work_item_live_badge("img-1").is_none());
    assert!(rt.state.work_item_live_badge("img-2-copy").is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

fn test_temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "ligma-test-{label}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = std::fs::create_dir_all(&dir);
    dir
}

#[test]
fn multi_select_assets_and_outputs_toggle_range_drag_into_folder_and_bulk_delete() {
    use crate::project::{OrganizedEntry, TreeSectionKind};
    use crate::workspace::TreeNavNode;

    let dir = test_temp_dir("multi-select-ops");
    let mut handle = Project::create(&dir, "Multi Select".to_owned()).unwrap();
    let wi = WorkItem::new_image("img-1", "Hero");
    let pp = WorkItem::new_video_post_process("pp-1", "Upscale");
    handle.project.work_items = vec![wi.clone(), pp];

    // Seed 4 asset files on disk and in project_files.
    let asset_paths = [
        "assets/a1.png",
        "assets/a2.png",
        "assets/a3.png",
        "assets/a4.png",
    ];
    for p in &asset_paths {
        std::fs::write(dir.join(p), b"PNG").unwrap();
    }

    // Seed 3 output files and records.
    let mut out_ids = Vec::new();
    for i in 1..=3 {
        let rel = format!("outputs/out-{i}.png");
        std::fs::write(dir.join(&rel), b"OUT").unwrap();
        let rec = handle.project.record_output_with_display_name(
            rel,
            3,
            wi.clone(),
            Vec::new(),
            Vec::new(),
            Some(format!("Output {i}")),
        );
        out_ids.push(rec.id);
    }

    let asset_folder = handle.project.assets_tree.create_folder(None, "Refs");
    let out_folder = handle.project.outputs_tree.create_folder(None, "Finals");

    let mut state = State::default();
    state.activate_project(handle, "Opened");
    state.project_files.assets = asset_paths.iter().map(|s| (*s).to_owned()).collect();
    state.project_files.outputs = (1..=3).map(|i| format!("outputs/out-{i}.png")).collect();

    // 1. Cmd+click toggle seeds from active single selection and toggles cleanly.
    state.select_tree_node_with_nav(
        TreeSelection::AssetFile("assets/a1.png".to_owned()),
        TreeNavNode::AssetFile("assets/a1.png".to_owned()),
    );
    state.toggle_select_asset("assets/a3.png".to_owned());
    assert_eq!(state.selected_assets.len(), 2);
    assert!(state.selected_assets.contains("assets/a1.png"));
    assert!(state.selected_assets.contains("assets/a3.png"));

    // 2. Shift+click range selection selects contiguous visual slice [a2..=a4].
    state.toggle_select_asset("assets/a1.png".to_owned()); // removes a1, anchor -> a3
    state.toggle_select_asset("assets/a3.png".to_owned()); // clears
    state.toggle_select_asset("assets/a2.png".to_owned()); // anchor -> a2
    state.range_select_asset("assets/a4.png".to_owned());
    assert_eq!(
        state.selected_keys_in_visual_order(TreeSectionKind::Assets),
        vec![
            "assets/a2.png".to_owned(),
            "assets/a3.png".to_owned(),
            "assets/a4.png".to_owned()
        ]
    );

    // 3. Multi-drag payload packs all selected assets in visual order; Video Post-Process rejects
    // non-video PNG images, while regular image work item attaches all 3 cleanly!
    let drag_assets = state.drag_item_for_asset("assets/a3.png");
    assert!(matches!(
        &drag_assets,
        LigmaDragItem::MultiAssets { rel_paths } if rel_paths.len() == 3
    ));
    state.attach_dropped_item_to_work_item("pp-1", &drag_assets);
    assert!(
        state.active_project.as_ref().unwrap().project.work_items[1]
            .inputs
            .is_empty(),
        "Video Post-Process must reject non-video image drops"
    );
    state.attach_dropped_item_to_work_item("img-1", &drag_assets);
    assert_eq!(
        state.active_project.as_ref().unwrap().project.work_items[0]
            .inputs
            .len(),
        3
    );

    // 4. Dragging MultiAssets into folder moves all 3 and clears selection.
    assert!(state.can_drop_in_section_folder(
        TreeSectionKind::Assets,
        &drag_assets,
        Some(asset_folder.as_str())
    ));
    state.move_dragged_entry_into_folder(
        TreeSectionKind::Assets,
        &drag_assets,
        Some(asset_folder.as_str()),
    );
    assert!(state.selected_assets.is_empty());
    let folder_children = state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .assets_tree
        .children
        .get(&asset_folder)
        .unwrap()
        .clone();
    assert_eq!(
        folder_children,
        vec![
            OrganizedEntry::Item {
                key: "assets/a2.png".to_owned()
            },
            OrganizedEntry::Item {
                key: "assets/a3.png".to_owned()
            },
            OrganizedEntry::Item {
                key: "assets/a4.png".to_owned()
            },
        ]
    );

    // 5. Outputs multi-select: selecting outputs clears assets selection, Move to folder works,
    // and bulk delete requires confirmation modal before deleting files & records.
    state.toggle_select_output(out_ids[0].clone(), "outputs/out-1.png".to_owned());
    state.toggle_select_output(out_ids[2].clone(), "outputs/out-3.png".to_owned());
    assert_eq!(state.selected_outputs.len(), 2);
    let drag_outs =
        state.drag_item_for_output(&out_ids[0], Some(out_ids[0].clone()), "outputs/out-1.png");
    assert!(matches!(
        &drag_outs,
        LigmaDragItem::MultiOutputs { items } if items.len() == 2
    ));
    let keys = state.selected_keys_in_visual_order(TreeSectionKind::Outputs);
    state.move_selected_entries_into_folder(
        TreeSectionKind::Outputs,
        keys,
        Some(out_folder.as_str()),
    );
    assert_eq!(
        state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .outputs_tree
            .children
            .get(&out_folder)
            .unwrap()
            .len(),
        2
    );

    // Select 2 outputs again and invoke bulk delete -> opens destructive confirmation modal!
    state.toggle_select_output(out_ids[0].clone(), "outputs/out-1.png".to_owned());
    state.toggle_select_output(out_ids[2].clone(), "outputs/out-3.png".to_owned());
    state.request_delete_selected(TreeSectionKind::Outputs);
    let confirm = state
        .delete_multi_confirm
        .clone()
        .expect("bulk delete must open confirmation dialog");
    assert_eq!(confirm.section, TreeSectionKind::Outputs);
    assert_eq!(confirm.keys.len(), 2);
    // Files are still untouched before confirmation.
    assert!(dir.join("outputs/out-1.png").is_file());
    assert!(dir.join("outputs/out-3.png").is_file());

    // Confirm bulk delete -> removes selected outputs from disk and output_history, keeps out-2.
    state.execute_delete_selected(confirm.section, confirm.keys);
    assert!(state.delete_multi_confirm.is_none());
    assert!(state.selected_outputs.is_empty());
    assert!(!dir.join("outputs/out-1.png").exists());
    assert!(dir.join("outputs/out-2.png").is_file());
    assert!(!dir.join("outputs/out-3.png").exists());
    assert_eq!(
        state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .output_history
            .len(),
        1
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn multi_select_ui_bar_context_menu_and_bulk_delete_modal_render() {
    use crate::project::TreeSectionKind;

    let dir = test_temp_dir("multi-select-ui");
    let mut handle = Project::create(&dir, "Multi Select UI".to_owned()).unwrap();
    let wi = WorkItem::new_image("img-1", "Shot");
    handle.project.work_items = vec![wi.clone()];
    let mut out_ids = Vec::new();
    for i in 1..=3 {
        let rel = format!("outputs/s{i}.png");
        std::fs::write(dir.join(&rel), b"PNG").unwrap();
        let rec = handle.project.record_output_with_display_name(
            rel,
            3,
            wi.clone(),
            Vec::new(),
            Vec::new(),
            Some(format!("Shot {i}")),
        );
        out_ids.push(rec.id);
    }
    let root_f = handle.project.outputs_tree.create_folder(None, "Best");
    let _sub_f = handle
        .project
        .outputs_tree
        .create_folder(Some(&root_f), "Sub");

    let mut init = State::default();
    init.activate_project(handle, "Opened");
    init.work_items_collapsed = true;
    init.assets_collapsed = true;
    init.project_files.outputs = (1..=3).map(|i| format!("outputs/s{i}.png")).collect();
    init.toggle_select_output(out_ids[0].clone(), "outputs/s1.png".to_owned());
    init.toggle_select_output(out_ids[1].clone(), "outputs/s2.png".to_owned());

    let mut rt = Runtime::new(
        init,
        view,
        (1280.0, 860.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt.frame(0.0);
    assert!(rt.find("outputs-multi-select-bar").is_some());
    assert!(rt.find("outputs-move-selected-btn").is_some());
    assert!(rt.find("outputs-delete-selected-btn").is_some());
    assert!(rt.find("outputs-clear-selected-btn").is_some());

    // Open "Move to..." picker via real click -> shows root, nested folders, and "+ New Folder with Selection".
    rt.click("outputs-move-selected-btn");
    assert!(rt.find("outputs-move-selected-dropdown").is_some());
    assert!(rt.find("outputs-move-opt-root").is_some());
    assert!(rt.find("outputs-move-new-folder-btn").is_some());

    // Open bulk delete modal via real click -> renders confirmation card & blocks background.
    rt.click("outputs-delete-selected-btn");
    assert!(crate::has_blocking_modal(&rt.state));
    assert!(rt.find("delete-multi-confirm-modal").is_some());
    assert!(rt.find("delete-multi-confirm").is_some());

    // Cancel modal via real click.
    rt.click("delete-multi-cancel");
    assert!(!crate::has_blocking_modal(&rt.state));

    // Context menu for multi-selection renders cleanly.
    let mut ctx_state = rt.state;
    ctx_state.context_menu = Some(ContextMenuState {
        target: ContextMenuTarget::MultiSelection {
            section: TreeSectionKind::Outputs,
            keys: vec![out_ids[0].clone(), out_ids[1].clone()],
        },
        x: 200.0,
        y: 300.0,
    });
    let mut rt_ctx = Runtime::new(
        ctx_state,
        view,
        (1280.0, 860.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt_ctx.frame(0.0);
    assert!(rt_ctx.find("multi-select-context-menu").is_some());
    assert!(rt_ctx.find("ctx-multi-new-folder").is_some());
    assert!(rt_ctx.find("ctx-multi-delete").is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn queue_output_folder_selector_creates_folder_after_queuing_and_routes_local_outputs() {
    use crate::project::{OrganizedEntry, TreeSectionKind};
    use crate::worker::QueueRunEvent;

    let dir = test_temp_dir("queue-output-folder-local");
    let mut handle = Project::create(&dir, "Batch Output Folder".to_owned()).unwrap();
    let mut wi = WorkItem::new_image("img-1", "Concept");
    wi.adapter = ModelAdapter::Mock;
    wi.model_id = "mock/image".to_owned();
    handle.project.work_items = vec![wi.clone()];

    // Create one root folder + one nested subfolder to verify dropdown only lists root folders.
    let existing_root = handle.project.outputs_tree.create_folder(None, "Shots");
    let nested_sub = handle
        .project
        .outputs_tree
        .create_folder(Some(&existing_root), "Nested Sub");

    let mut init = State::default();
    init.activate_project(handle, "Opened");

    // Stage 3 items FIRST before choosing any output folder (e.g. user queued 100+ items first!).
    for _ in 0..3 {
        init.enqueue_work_item(0);
    }
    assert_eq!(
        init.active_project
            .as_ref()
            .unwrap()
            .project
            .queued_items
            .len(),
        3
    );
    assert_eq!(
        init.active_project
            .as_ref()
            .unwrap()
            .project
            .queue_output_folder_id,
        None
    );

    let mut rt = Runtime::new(
        init,
        view,
        (1280.0, 860.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt.frame(0.0);
    assert!(rt.find("queue-output-folder-btn").is_some());

    // Open dropdown via real click: verify Outputs (Root), root folder "Shots", and "+ New Folder..." are shown,
    // while nested subfolder is NOT listed.
    rt.click("queue-output-folder-btn");
    assert!(rt.find("queue-output-folder-dropdown").is_some());
    assert!(rt.find("queue-output-folder-opt-root").is_some());
    assert!(
        rt.find(&format!("queue-output-folder-opt-{existing_root}"))
            .is_some()
    );
    assert!(
        rt.find(&format!("queue-output-folder-opt-{nested_sub}"))
            .is_none(),
        "queue output folder selector should only show root-level folders"
    );
    assert!(rt.find("queue-output-folder-new-btn").is_some());

    // Click "+ New Folder..." and create a brand-new root folder directly from the selector AFTER queuing items!
    rt.click("queue-output-folder-new-btn");
    assert!(rt.find("queue-output-new-folder-input").is_some());
    rt.state.queue_new_folder_edit = rune::TextEdit::new("Batch 42");
    rt.click("queue-output-new-folder-create");
    assert!(rt.state.open_dropdown.is_none());
    let batch_folder_id = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .queue_output_folder_id
        .clone()
        .expect("new folder must be selected");
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .outputs_tree
            .folder(&batch_folder_id)
            .unwrap()
            .name,
        "Batch 42"
    );

    // Run queued items locally -> active_local_output_folder_id freezes the selected folder.
    let queued = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .queued_items
        .clone();
    let step_ids: Vec<String> = queued.iter().map(|q| q.id.clone()).collect();
    rt.state.execute_queued_items(queued, true);
    assert_eq!(
        rt.state.active_local_output_folder_id.as_deref(),
        Some(batch_folder_id.as_str())
    );

    // Simulate all 3 items finishing -> every output lands directly inside "Batch 42"!
    for (idx, sid) in step_ids.iter().enumerate() {
        let rel = format!("outputs/batch42_{idx}.png");
        std::fs::write(dir.join(&rel), b"PNG").unwrap();
        let mut prod = wi.clone();
        prod.id = sid.clone();
        prod.output_path = rel.clone();
        rt.state.apply_event(AppEvent::QueueEvent {
            project_root: dir.clone(),
            event: QueueRunEvent::ItemDone {
                work_item_id: sid.clone(),
                output_path: rel,
                size_bytes: 3,
                skipped: false,
                elapsed_ms: 100,
                produced_item: Box::new(prod),
                upstream_items: Vec::new(),
                provenance_blobs: Vec::new(),
            },
        });
    }
    rt.state.apply_event(AppEvent::QueueEvent {
        project_root: dir.clone(),
        event: QueueRunEvent::QueueFinished {
            completed: 3,
            failed: 0,
        },
    });
    assert!(rt.state.active_local_output_folder_id.is_none());

    let proj = &rt.state.active_project.as_ref().unwrap().project;
    assert_eq!(proj.output_history.len(), 3);
    let placed = proj
        .outputs_tree
        .children
        .get(&batch_folder_id)
        .expect("Batch 42 folder should contain generated outputs");
    assert_eq!(placed.len(), 3);
    for rec in &proj.output_history {
        assert!(placed.contains(&OrganizedEntry::Item {
            key: rec.id.clone()
        }));
    }

    // Deleting the selected folder safely resets `queue_output_folder_id` back to None (Root).
    rt.state
        .execute_delete_folder(TreeSectionKind::Outputs, batch_folder_id, false);
    assert_eq!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .queue_output_folder_id,
        None
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn queue_output_folder_pipelined_lan_batches_and_background_recording_isolate_targets() {
    use crate::RemoteServerState;
    use crate::config::RememberedServer;
    use crate::project::OrganizedEntry;
    use crate::worker::QueueRunEvent;

    let dir_a = test_temp_dir("queue-folder-lan-a");
    let dir_b = test_temp_dir("queue-folder-lan-b");
    let mut handle_a = Project::create(&dir_a, "Project A".to_owned()).unwrap();
    let handle_b = Project::create(&dir_b, "Project B".to_owned()).unwrap();

    let mut wi = WorkItem::new_image("img-1", "Scene");
    wi.adapter = ModelAdapter::Mock;
    wi.model_id = "mock/image".to_owned();
    handle_a.project.work_items = vec![wi.clone()];
    let folder_a = handle_a.project.outputs_tree.create_folder(None, "Pass 1");
    let folder_b = handle_a.project.outputs_tree.create_folder(None, "Pass 2");
    handle_a.project.save(&dir_a).unwrap();

    let mut state = State::default();
    let srv_id = "srv-folder-test".to_owned();
    state.config.remembered_servers.push(RememberedServer {
        id: srv_id.clone(),
        name: "Studio RTX".to_owned(),
        host: "127.0.0.1".to_owned(),
        port: 47820,
        last_gpu_summary: "RTX".to_owned(),
        auth_token: None,
    });
    state.remote_server_states.insert(
        srv_id.clone(),
        RemoteServerState::Connected(Box::new(crate::network::ServerInfo {
            server_id: srv_id.clone(),
            server_name: "Studio RTX".to_owned(),
            hostname: "studio-rtx".to_owned(),
            app_version: "0.1.0".to_owned(),
            hardware: crate::hardware::HardwareProfile::default(),
            deps: crate::deps::DependencyReport::default(),
            cached_models: Vec::new(),
            port: 47820,
            queue: Vec::new(),
        })),
    );
    handle_a.project.system.execution_server_id = Some(srv_id);
    state.activate_project(handle_a, "Opened");

    // Batch 1 -> Pass 1
    state.set_queue_output_folder(Some(folder_a.clone()));
    state.enqueue_work_item(0);
    let batch1 = state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .queued_items
        .clone();
    let b1_id = batch1[0].id.clone();
    state.execute_queued_items(batch1, true);
    let runner1 = state.active_remote_jobs[0].runner_id.clone();
    assert_eq!(
        state.active_remote_jobs[0]
            .target_output_folder_id
            .as_deref(),
        Some(folder_a.as_str())
    );

    // Batch 2 (pipelined) -> Pass 2
    state.set_queue_output_folder(Some(folder_b.clone()));
    state.enqueue_work_item(0);
    let batch2 = state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .queued_items
        .clone();
    let b2_id = batch2[0].id.clone();
    state.execute_queued_items(batch2, true);
    let runner2 = state.active_remote_jobs[1].runner_id.clone();
    assert_eq!(
        state.active_remote_jobs[1]
            .target_output_folder_id
            .as_deref(),
        Some(folder_b.as_str())
    );

    // Complete Batch 1 while Project A is active -> lands in Pass 1 (NOT Pass 2!).
    std::fs::write(dir_a.join("outputs/p1.png"), b"P1").unwrap();
    let mut prod1 = wi.clone();
    prod1.id = b1_id.clone();
    prod1.output_path = "outputs/p1.png".to_owned();
    state.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir_a.clone(),
        runner_id: runner1,
        event: QueueRunEvent::ItemDone {
            work_item_id: b1_id,
            output_path: "outputs/p1.png".to_owned(),
            size_bytes: 2,
            skipped: false,
            elapsed_ms: 50,
            produced_item: Box::new(prod1),
            upstream_items: Vec::new(),
            provenance_blobs: Vec::new(),
        },
    });
    let rec1_id = state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .output_history[0]
        .id
        .clone();
    assert!(
        state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .outputs_tree
            .children
            .get(&folder_a)
            .unwrap()
            .contains(&OrganizedEntry::Item { key: rec1_id })
    );

    // Persist Project A and switch to Project B, then complete Batch 2 in background!
    state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .save(&dir_a)
        .unwrap();
    state.activate_project(handle_b, "Opened");

    std::fs::write(dir_a.join("outputs/p2.png"), b"P2").unwrap();
    let mut prod2 = wi.clone();
    prod2.id = b2_id.clone();
    prod2.output_path = "outputs/p2.png".to_owned();
    state.apply_event(AppEvent::RemoteQueueEvent {
        project_root: dir_a.clone(),
        runner_id: runner2,
        event: QueueRunEvent::ItemDone {
            work_item_id: b2_id,
            output_path: "outputs/p2.png".to_owned(),
            size_bytes: 2,
            skipped: false,
            elapsed_ms: 50,
            produced_item: Box::new(prod2),
            upstream_items: Vec::new(),
            provenance_blobs: Vec::new(),
        },
    });

    // Reload Project A from disk and verify Batch 2's background output landed in Pass 2!
    let reloaded = Project::load(&dir_a).unwrap();
    let rec2 = reloaded
        .project
        .output_record_by_path("outputs/p2.png")
        .expect("background output recorded on disk");
    assert!(
        reloaded
            .project
            .outputs_tree
            .children
            .get(&folder_b)
            .unwrap()
            .contains(&OrganizedEntry::Item {
                key: rec2.id.clone()
            })
    );

    let _ = std::fs::remove_dir_all(&dir_a);
    let _ = std::fs::remove_dir_all(&dir_b);
}

#[test]
fn concat_and_multiclip_post_process_ui_reorder_per_join_override_and_multi_drop() {
    use crate::project::{ConcatConfig, ConcatTransitionKind, VideoCodec};

    let dir = test_temp_dir("concat-multiclip-ui");
    let mut handle = Project::create(&dir, "Concat & Multi-Clip Post".to_owned()).unwrap();
    let pp = WorkItem::new_video_post_process("pp-1", "Multi Post");
    let concat_wi = WorkItem::new_concat("concat-1", "Final Stitch");
    handle.project.work_items = vec![pp, concat_wi];

    for i in 1..=3 {
        std::fs::write(dir.join(format!("assets/clip{i}.mp4")), b"MP4").unwrap();
    }

    // 1. ConcatConfig serde roundtrip, legacy alias parsing, sanitize, and per-join overrides.
    let raw_json = r#"{
        "transition": "fadeblack",
        "transition_duration_s": 99.0,
        "morph_frames": 100,
        "trim_start_frames": 99,
        "trim_end_frames": 2,
        "drop_duplicate_bridge_frame": true,
        "target_fps": 60,
        "join_overrides": [
            {"join_index": 1, "transition": "rife_morph"},
            {"join_index": 0, "transition": "smoothleft"}
        ]
    }"#;
    let mut parsed: ConcatConfig = serde_json::from_str(raw_json).unwrap();
    parsed.sanitize();
    assert_eq!(parsed.transition, ConcatTransitionKind::DipToBlack);
    assert!((parsed.transition_duration_s - 3.0).abs() < 1e-4);
    assert_eq!(parsed.morph_frames, 24);
    assert_eq!(parsed.trim_start_frames, 24);
    assert_eq!(parsed.trim_end_frames, 2);
    assert!(parsed.drop_duplicate_bridge_frame);
    assert_eq!(parsed.target_fps, Some(60));
    assert_eq!(
        parsed.effective_join_transition(0),
        ConcatTransitionKind::SmoothLeft
    );
    assert_eq!(
        parsed.effective_join_transition(1),
        ConcatTransitionKind::RifeMorph
    );
    assert!(parsed.uses_rife_morph(3));
    parsed.prune_overrides_for_clip_count(2);
    assert!(!parsed.uses_rife_morph(2));

    // 2. Multi-select drop of 3 videos onto VideoPostProcess attaches all 3 clips!
    let mut init = State::default();
    init.activate_project(handle, "Opened");
    init.project_files.assets = vec![
        "assets/clip1.mp4".to_owned(),
        "assets/clip2.mp4".to_owned(),
        "assets/clip3.mp4".to_owned(),
    ];
    let multi_vids = LigmaDragItem::MultiAssets {
        rel_paths: init.project_files.assets.clone(),
    };
    init.attach_dropped_item_to_work_item("pp-1", &multi_vids);
    assert_eq!(
        init.active_project.as_ref().unwrap().project.work_items[0]
            .inputs
            .len(),
        3,
        "VideoPostProcess must accept multiple dropped video clips"
    );

    // 3. Render multi-clip VideoPostProcess UI -> Clip Stitching & Transitions card + per-join controls appear!
    init.select_tree_node(TreeSelection::WorkItemConfig("pp-1".to_owned()));
    let mut rt = Runtime::new(
        init,
        view,
        (1280.0, 960.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt.frame(0.0);
    assert!(rt.find("pp-input-video-card").is_some());
    assert!(rt.find("pp-stage-stitch").is_some());
    assert!(rt.find("pp-join-btn-0").is_some());
    assert!(rt.find("pp-join-btn-1").is_some());
    assert!(rt.find("pp-move-dn-0").is_some());

    // Reorder clip 1 down -> clip2.mp4 moves to index 0, clip1.mp4 moves to index 1!
    rt.click("pp-move-dn-0");
    assert!(matches!(
        &rt.state.active_project.as_ref().unwrap().project.work_items[0].inputs[0],
        WorkInput::AssetFile {
            path,
            role: InputRole::VideoClip,
        } if path.ends_with("clip2.mp4")
    ));

    // Open Join 1->2 override menu and pick RIFE Morph.
    rt.click("pp-join-btn-0");
    assert!(rt.find("pp-join-0-opt-rife_morph").is_some());
    rt.click("pp-join-0-opt-rife_morph");
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .concat
            .effective_join_transition(0),
        ConcatTransitionKind::RifeMorph
    );

    // 4. Switch to standalone VideoConcat work item -> dedicated concat form renders with FPS/codec controls.
    let mut c_state = rt.state;
    c_state.attach_dropped_item_to_work_item("concat-1", &multi_vids);
    c_state.select_tree_node(TreeSelection::WorkItemConfig("concat-1".to_owned()));
    let mut rt_c = Runtime::new(
        c_state,
        view,
        (1280.0, 960.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt_c.frame(0.0);
    assert!(rt_c.find("simple-concat-config-concat-1").is_some());
    assert!(rt_c.find("concat-transitions-card").is_some());
    assert!(rt_c.find("concat-encoding-card").is_some());
    assert!(rt_c.find("wi-fps-match").is_some());
    assert!(rt_c.find("wi-fps-60").is_some());
    assert!(rt_c.find("concat-codec-prores_422_hq").is_some());

    // Selecting ProRes 422 HQ on standalone Concat syncs output extension to .mov!
    rt_c.state.mutate_work_item_autosave("concat-1", |wi| {
        wi.tuning.concat.encoding.codec = VideoCodec::ProRes422Hq;
        wi.tuning.concat.sanitize();
        wi.output_path =
            crate::project::sync_video_output_extension(&wi.output_path, VideoCodec::ProRes422Hq);
    });
    assert!(
        rt_c.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items[1]
            .output_path
            .ends_with(".mov")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn lora_train_work_item_ui_workflow_and_downstream_chaining() {
    let dir = std::env::temp_dir().join(format!(
        "ligma-lora-train-ui-test-{}",
        project::new_uuid_v4()
    ));
    let _ = std::fs::create_dir_all(dir.join("assets"));
    let _ = std::fs::create_dir_all(dir.join("outputs"));
    std::fs::write(dir.join("assets/ref1.png"), b"png1").unwrap();
    std::fs::write(dir.join("assets/ref2.png"), b"png2").unwrap();

    let mut proj = Project::new("LoRA UI Test");
    let mut img_wi = WorkItem::new_image("img-1", "Scene 1");
    img_wi.select_model("black-forest-labs/FLUX.2-klein-9b-kv".to_owned(), None);
    proj.work_items = vec![img_wi];

    let state = State {
        active_project: Some(ProjectHandle {
            root: dir.clone(),
            project: proj,
        }),
        hf_cached_models: vec![
            crate::hf::cache::CachedModel {
                repo_id: "black-forest-labs/FLUX.2-klein-base-9B".to_owned(),
                category: crate::hf::cache::ModelCategory::ImageGeneration,
                size_bytes: 29_000_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/hf/klein-base-9b"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(project::ModelAdapter::Flux2KleinKv),
                supported_categories: vec![crate::hf::cache::ModelCategory::ImageGeneration],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            crate::hf::cache::CachedModel {
                repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
                category: crate::hf::cache::ModelCategory::ImageGeneration,
                size_bytes: 29_000_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/hf/klein-9b-kv"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(project::ModelAdapter::Flux2KleinKv),
                supported_categories: vec![crate::hf::cache::ModelCategory::ImageGeneration],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
        ],
        ..State::default()
    };

    // 1. Click `+ LoRA` button in workspace tree -> adds LoraTrain work item.
    let mut rt = Runtime::new(
        state,
        view,
        (1280.0, 960.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt.frame(0.0);
    let (bx, by) = rt.find("wi-add-lora").expect("+ LoRA button should render");
    rt.pointer_down(bx, by);
    rt.pointer_up(bx, by);
    rt.frame(1.0 / 60.0);

    let lora_id = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.kind == project::WorkItemKind::LoraTrain)
        .expect("LoraTrain work item should be added")
        .id
        .clone();

    // 2. Select FLUX.2-klein-base-9B -> dedicated LoRA training form renders with presets & rank controls.
    let mut state2 = rt.state;
    state2.mutate_work_item_autosave(&lora_id, |wi| {
        wi.select_model(
            "black-forest-labs/FLUX.2-klein-base-9B".to_owned(),
            Some(project::ModelAdapter::LoraTrain),
        );
    });
    state2.select_tree_node(TreeSelection::WorkItemConfig(lora_id.clone()));
    let mut rt = Runtime::new(
        state2,
        view,
        (1280.0, 960.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt.frame(0.0);
    assert!(
        rt.find(&format!("simple-lora-train-config-{lora_id}"))
            .is_some()
    );
    assert!(rt.find("lt-preset-character").is_some());
    assert!(rt.find("lt-preset-style").is_some());
    assert!(rt.find("lt-rank-16").is_some());

    // 3. Multi-drop image assets onto LoraTrain -> attaches with TrainingSample role; rejects non-images.
    let multi_imgs = LigmaDragItem::MultiAssets {
        rel_paths: vec!["assets/ref1.png".to_owned(), "assets/ref2.png".to_owned()],
    };
    rt.state
        .attach_dropped_item_to_work_item(&lora_id, &multi_imgs);
    let lora_wi = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.id == lora_id)
        .unwrap();
    assert_eq!(lora_wi.inputs.len(), 2);
    assert_eq!(lora_wi.inputs[0].role(), project::InputRole::TrainingSample);

    // 4. Dragging the LoraTrain work item onto Scene 1 (ImageGenerate) attaches with InputRole::Lora!
    rt.state.attach_dropped_item_to_work_item(
        "img-1",
        &LigmaDragItem::WorkItem {
            work_item_id: lora_id.clone(),
        },
    );
    let scene_wi = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.id == "img-1")
        .unwrap();
    assert_eq!(scene_wi.inputs.len(), 1);
    assert_eq!(scene_wi.inputs[0].role(), project::InputRole::Lora);

    // 5. One-click `create_image_work_item_for_lora` creates a pre-configured FLUX.2-klein Image item.
    rt.state
        .create_image_work_item_for_lora("outputs/lora-1.safetensors".to_owned());
    let created = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .last()
        .unwrap();
    assert_eq!(created.kind, project::WorkItemKind::ImageGenerate);
    assert_eq!(created.model_id, "black-forest-labs/FLUX.2-klein-9b-kv");
    assert_eq!(created.tuning.loras.len(), 1);
    assert_eq!(
        created.tuning.loras[0].repo_id,
        "outputs/lora-1.safetensors"
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn character_dataset_studio_ui_workflow_scoring_and_lora_handoff() {
    let dir =
        std::env::temp_dir().join(format!("ligma_char_studio_test_{}", project::new_uuid_v4()));
    let _ = std::fs::create_dir_all(dir.join("assets"));
    let _ = std::fs::create_dir_all(dir.join("outputs"));
    std::fs::write(dir.join("assets/hero.png"), b"hero").unwrap();
    std::fs::write(dir.join("outputs/s2_01_a.png"), b"a").unwrap();
    std::fs::write(dir.join("outputs/s2_01_b.png"), b"b").unwrap();

    let mut proj = Project::new("Character Studio Test");
    let img = WorkItem::new_image("img-hero", "Hero Portrait");
    proj.work_items.push(img);

    let state = State {
        hf_cached_models: vec![
            crate::hf::cache::CachedModel {
                repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
                category: crate::hf::cache::ModelCategory::ImageGeneration,
                size_bytes: 18_000_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux2-klein-kv"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(project::ModelAdapter::Flux2KleinKv),
                supported_categories: vec![crate::hf::cache::ModelCategory::ImageGeneration],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
            crate::hf::cache::CachedModel {
                repo_id: "black-forest-labs/FLUX.2-klein-base-9B".to_owned(),
                category: crate::hf::cache::ModelCategory::ImageGeneration,
                size_bytes: 18_000_000_000,
                snapshot_count: 1,
                path: PathBuf::from("/cache/flux2-klein-base"),
                gguf_files: Vec::new(),
                gguf_variants: Vec::new(),
                mmproj_files: Vec::new(),
                cached_weight_files: Vec::new(),
                supported: true,
                detected_adapter: Some(project::ModelAdapter::Flux2KleinKv),
                supported_categories: vec![crate::hf::cache::ModelCategory::ImageGeneration],
                incomplete: false,
                incomplete_bytes: 0,
                incomplete_blob_count: 0,
                pending_download_selection: None,
                lora: None,
            },
        ],
        active_project: Some(ProjectHandle {
            root: dir.clone(),
            project: proj,
        }),
        ..State::default()
    };

    // 1. Click "+ Character" in Work Items header -> auto-selects FLUX.2-klein-9b-kv and opens form.
    let mut rt = Runtime::new(
        state,
        view,
        (1280.0, 960.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt.frame(0.0);
    let (bx, by) = rt
        .find("wi-add-character")
        .expect("+ Character button should render");
    rt.pointer_down(bx, by);
    rt.pointer_up(bx, by);
    rt.frame(1.0 / 60.0);

    let char_id = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.kind == project::WorkItemKind::CharacterDataset)
        .expect("CharacterDataset work item should be added")
        .id
        .clone();

    assert!(rt.find("simple-character-dataset-config").is_some());
    assert!(rt.find("char-run-stage1").is_some());
    assert!(rt.find("char-run-stage2").is_some());
    assert!(rt.find("char-create-lora").is_some());

    // 2. Attach hero asset, add two candidate outputs for s2-01, and apply CharacterScoringFinished.
    rt.state.attach_dropped_item_to_work_item(
        &char_id,
        &LigmaDragItem::Asset {
            rel_path: "assets/hero.png".to_owned(),
        },
    );
    {
        let h = rt.state.active_project.as_mut().unwrap();
        let rec_a = h.project.record_output(
            "outputs/s2_01_a.png".to_owned(),
            100,
            WorkItem::new_image("tmp-a", "Shot A"),
            Vec::new(),
        );
        let rec_b = h.project.record_output(
            "outputs/s2_01_b.png".to_owned(),
            100,
            WorkItem::new_image("tmp-b", "Shot B"),
            Vec::new(),
        );
        let char_wi = h
            .project
            .work_items
            .iter_mut()
            .find(|w| w.id == char_id)
            .unwrap();
        char_wi.tuning.character_dataset.trigger_word = "mira9k".to_owned();
        char_wi.tuning.character_dataset.class_token = "woman".to_owned();
        char_wi.tuning.character_dataset.record_candidate(
            "s2-01",
            rec_a.id.clone(),
            rec_a.path.clone(),
            1001,
        );
        char_wi.tuning.character_dataset.record_candidate(
            "s2-01",
            rec_b.id.clone(),
            rec_b.path.clone(),
            1002,
        );
        rt.state.sync_simple_edits_from_selection();
        let report = crate::character_score::CharacterScoreReport {
            engine: "opencv_sface".to_owned(),
            requested_engine: project::CharacterScoringEngine::Auto,
            hero_faces_detected: 1,
            warnings: Vec::new(),
            results: vec![
                crate::character_score::CharacterScoreEntry {
                    output_id: rec_a.id.clone(),
                    identity_score: Some(0.55),
                    face_detected: true,
                    face_px: 240,
                    sharpness: 0.72,
                    yaw_bucket: Some("front".to_owned()),
                    duplicate_of: None,
                    vision_score: None,
                    vision_note: None,
                },
                crate::character_score::CharacterScoreEntry {
                    output_id: rec_b.id.clone(),
                    identity_score: Some(0.84),
                    face_detected: true,
                    face_px: 260,
                    sharpness: 0.85,
                    yaw_bucket: Some("front".to_owned()),
                    duplicate_of: None,
                    vision_score: None,
                    vision_note: None,
                },
            ],
        };
        rt.state.apply_event(AppEvent::CharacterScoringFinished {
            project_root: dir.clone(),
            work_item_id: char_id.clone(),
            uses_gpu: false,
            result: Ok(report),
        });
    }

    // Best-of-K picked candidate B (0.84 > 0.55).
    {
        let char_wi = rt
            .state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .iter()
            .find(|w| w.id == char_id)
            .unwrap();
        let cands = &char_wi.tuning.character_dataset.candidates["s2-01"];
        assert!(!cands[0].selected);
        assert!(cands[1].selected);
    }

    // 3. One-click LoRA handoff creates a linked Character-preset LoraTrain item with base-9B + captions.
    rt.state
        .create_or_update_lora_from_character(char_id.clone());
    let lora_wi = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.kind == project::WorkItemKind::LoraTrain)
        .expect("LoraTrain item should be created by handoff");
    assert_eq!(lora_wi.model_id, "black-forest-labs/FLUX.2-klein-base-9B");
    assert_eq!(lora_wi.tuning.lora_train.trigger_word, "mira9k");
    assert_eq!(lora_wi.tuning.lora_train.class_token, "woman");
    assert_eq!(lora_wi.inputs.len(), 2); // Hero + 1 selected shot
    assert!(lora_wi.input_descriptions[1].starts_with("mira9k woman"));

    // 4. Multi-select "Train LoRA from Selected..." also creates a LoraTrain item cleanly.
    rt.state.create_lora_from_selection(
        project::TreeSectionKind::Assets,
        vec!["assets/hero.png".to_owned()],
    );
    let lora_count = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .filter(|w| w.kind == project::WorkItemKind::LoraTrain)
        .count();
    assert_eq!(lora_count, 2);

    // 5. Local LLM shot tailoring event patches Stage 2 shot titles, prompts, outfits, and switches pack to Custom.
    rt.state.apply_event(AppEvent::CharacterShotsTailored {
        project_root: dir.clone(),
        work_item_id: char_id.clone(),
        planned_skeleton: None,
        clear_stage2_candidates: false,
        result: Ok(vec![crate::prompt_expand::TailoredShotPatch {
            id: "s2-01".to_owned(),
            label: "Noir Blind Shadows Close-Up".to_owned(),
            prompt_body: "Tight noir close-up under venetian blind shadows, {outfit}.".to_owned(),
            caption_template: "{trigger}, noir close-up under blind shadows, {outfit}".to_owned(),
            outfit_hint: "wearing a 1920s tweed trench coat".to_owned(),
        }]),
    });
    {
        let char_wi = rt
            .state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .iter()
            .find(|w| w.id == char_id)
            .unwrap();
        let s2_01 = char_wi
            .tuning
            .character_dataset
            .shots
            .iter()
            .find(|s| s.id == "s2-01")
            .unwrap();
        assert_eq!(s2_01.label, "Noir Blind Shadows Close-Up");
        assert!(s2_01.prompt_body.contains("venetian blind shadows"));
        assert_eq!(s2_01.outfit_hint, "wearing a 1920s tweed trench coat");
        assert_eq!(
            char_wi.tuning.character_dataset.pack_size,
            project::CharacterPackSize::Custom
        );
    }

    // 6. Small-face polish event updates candidate path & records polished OutputRecord.
    std::fs::write(dir.join("outputs/s2_01_b_polished.png"), b"polished").unwrap();
    let cand_b_id = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.id == char_id)
        .unwrap()
        .tuning
        .character_dataset
        .candidates["s2-01"][1]
        .output_id
        .clone();
    rt.state.apply_event(AppEvent::CharacterFacesPolished {
        project_root: dir.clone(),
        work_item_id: char_id.clone(),
        result: Ok(crate::character_score::PolishFacesReport {
            engine: "codeformer".to_owned(),
            polished: vec![crate::character_score::PolishedFaceEntry {
                output_id: cand_b_id,
                new_rel_path: "outputs/s2_01_b_polished.png".to_owned(),
                face_px: 96,
                size_bytes: 0,
            }],
            skipped: 0,
            warnings: Vec::new(),
        }),
    });
    let updated_rel = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.id == char_id)
        .unwrap()
        .tuning
        .character_dataset
        .candidates["s2-01"][1]
        .rel_path
        .clone();
    assert_eq!(updated_rel, "outputs/s2_01_b_polished.png");

    // 7. Regression: CharacterHeroAnalyzed in Simple mode must NOT wipe its own Vision LLM
    //    results on save, and must survive Advanced JSON mode too.
    rt.state
        .select_tree_node(TreeSelection::WorkItemConfig(char_id.clone()));
    rt.state.set_editor_config_mode(ConfigEditMode::Simple);
    assert!(
        !rt.state.sync_live_editor_state(),
        "CharacterDataset Simple form should remain idle-quiet"
    );
    rt.state.apply_event(AppEvent::CharacterHeroAnalyzed {
        project_root: dir.clone(),
        work_item_id: char_id.clone(),
        result: Ok(crate::prompt_expand::CharacterHeroAnalysis {
            identity_summary: "green eyes, auburn wavy hair, freckles".to_owned(),
            removable_traits: "red hoodie, park bench".to_owned(),
            suggested_class_token: "woman".to_owned(),
            detected_domain: project::CharacterDomainPreset::Photorealistic,
        }),
    });
    let ch_after_vlm = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.id == char_id)
        .unwrap()
        .tuning
        .character_dataset
        .clone();
    assert_eq!(
        ch_after_vlm.identity_summary,
        "green eyes, auburn wavy hair, freckles"
    );
    assert_eq!(ch_after_vlm.removable_traits, "red hoodie, park bench");
    assert_eq!(
        rt.state.simple_tuning.char_identity_summary.text,
        "green eyes, auburn wavy hair, freckles"
    );

    // Switch to Advanced JSON mode and ensure async CharacterShotsTailored survives autosave!
    rt.state.set_editor_config_mode(ConfigEditMode::Advanced);
    rt.state.apply_event(AppEvent::CharacterShotsTailored {
        project_root: dir.clone(),
        work_item_id: char_id.clone(),
        planned_skeleton: None,
        clear_stage2_candidates: false,
        result: Ok(vec![crate::prompt_expand::TailoredShotPatch {
            id: "s2-01".to_owned(),
            label: "Rainy Noir Alley Close-Up".to_owned(),
            prompt_body: "Rainy noir alley close-up, {outfit}.".to_owned(),
            caption_template: "{trigger}, rainy noir alley close-up, {outfit}".to_owned(),
            outfit_hint: "wearing a belted trench coat".to_owned(),
        }]),
    });
    let tailored_s2_01 = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.id == char_id)
        .unwrap()
        .tuning
        .character_dataset
        .shots
        .iter()
        .find(|s| s.id == "s2-01")
        .unwrap()
        .clone();
    assert_eq!(tailored_s2_01.label, "Rainy Noir Alley Close-Up");
    assert!(tailored_s2_01.prompt_body.contains("Rainy noir alley"));

    // 8. Updating an existing linked LoRA preserves custom rank/steps instead of clobbering them.
    {
        let h = rt.state.active_project.as_mut().unwrap();
        let lora_wi = h
            .project
            .work_items
            .iter_mut()
            .find(|w| w.kind == project::WorkItemKind::LoraTrain)
            .unwrap();
        lora_wi.tuning.lora_train.rank = 32;
        lora_wi.tuning.lora_train.steps = 1500;
    }
    rt.state
        .create_or_update_lora_from_character(char_id.clone());
    let lora_after = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.kind == project::WorkItemKind::LoraTrain)
        .unwrap();
    assert_eq!(lora_after.tuning.lora_train.rank, 32);
    assert_eq!(lora_after.tuning.lora_train.steps, 1500);

    // 9. Duplicating a CHAR item selects WorkItemConfig, resets linked LoRA / output folder,
    //    and preserves existing shot candidates for reuse.
    let orig_cand_count = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.id == char_id)
        .unwrap()
        .tuning
        .character_dataset
        .candidates
        .len();
    let char_idx = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .position(|w| w.id == char_id)
        .unwrap();
    rt.state.duplicate_work_item(char_idx);
    let dup_id = match &rt.state.tree_selection {
        TreeSelection::WorkItemConfig(id) => id.clone(),
        other => panic!("expected WorkItemConfig after duplicating CHAR, got {other:?}"),
    };
    let dup_wi = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.id == dup_id)
        .unwrap();
    assert!(
        dup_wi
            .tuning
            .character_dataset
            .linked_lora_work_item_id
            .is_none()
    );
    assert!(dup_wi.tuning.character_dataset.output_folder_id.is_none());
    assert_eq!(
        dup_wi.tuning.character_dataset.candidates.len(),
        orig_cand_count
    );

    // 10. visible_tree_nodes excludes hidden prompt sub-nodes on CHAR and includes Tuning.
    let vis = rt.state.visible_tree_nodes();
    assert!(!vis.iter().any(|(n, _)| matches!(
        n,
        crate::workspace::TreeNavNode::WorkItemPrompt(id) if id == &char_id
    )));
    assert!(vis.iter().any(|(n, _)| matches!(
        n,
        crate::workspace::TreeNavNode::WorkItemConfig(id) if id == &char_id
    )));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn character_simple_settings_preserves_curation_inspection_and_typing_across_background_events() {
    let dir =
        std::env::temp_dir().join(format!("ligma-char-state-reset-{}", project::new_uuid_v4()));
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::create_dir_all(dir.join("outputs")).unwrap();
    std::fs::write(dir.join("assets/hero.png"), b"hero").unwrap();
    std::fs::write(dir.join("outputs/s1_a.png"), b"a").unwrap();
    std::fs::write(dir.join("outputs/s1_b.png"), b"b").unwrap();
    std::fs::write(dir.join("outputs/s1_c.png"), b"c").unwrap();
    std::fs::write(dir.join("outputs/s2_a.png"), b"d").unwrap();

    let mut proj = Project::new("Character Curation Regression");
    let mut ch = WorkItem::new_character_dataset("char-1", "Mira");
    ch.select_model(
        "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
        Some(project::ModelAdapter::Flux2KleinKv),
    );
    ch.inputs.push(WorkInput::AssetFile {
        path: "assets/hero.png".to_owned(),
        role: project::InputRole::Reference,
    });
    let r_a = proj.record_output(
        "outputs/s1_a.png".to_owned(),
        10,
        WorkItem::new_image("s1a", "s1a"),
        Vec::new(),
    );
    let r_b = proj.record_output(
        "outputs/s1_b.png".to_owned(),
        10,
        WorkItem::new_image("s1b", "s1b"),
        Vec::new(),
    );
    let r_c = proj.record_output(
        "outputs/s1_c.png".to_owned(),
        10,
        WorkItem::new_image("s1c", "s1c"),
        Vec::new(),
    );
    let r_s2 = proj.record_output(
        "outputs/s2_a.png".to_owned(),
        10,
        WorkItem::new_image("s2a", "s2a"),
        Vec::new(),
    );
    ch.tuning
        .character_dataset
        .record_candidate("s1-front", r_a.id.clone(), r_a.path.clone(), 101);
    ch.tuning
        .character_dataset
        .record_candidate("s1-front", r_b.id.clone(), r_b.path.clone(), 102);
    ch.tuning
        .character_dataset
        .record_candidate("s1-front", r_c.id.clone(), r_c.path.clone(), 103);
    ch.tuning
        .character_dataset
        .record_candidate("s2-01", r_s2.id.clone(), r_s2.path.clone(), 201);
    // Promote #1 as anchor, then manually select #2.
    ch.tuning
        .character_dataset
        .toggle_anchor_promotion("s1-front", &r_a.id);
    ch.tuning
        .character_dataset
        .set_candidate_selected("s1-front", &r_b.id, true);
    proj.work_items.push(ch);

    let mut state = State {
        active_project: Some(ProjectHandle {
            root: dir.clone(),
            project: proj,
        }),
        ..State::default()
    };
    state.expanded_items.insert("char-1".to_owned());
    state.select_tree_node(TreeSelection::WorkItemConfig("char-1".to_owned()));
    state.set_editor_config_mode(ConfigEditMode::Simple);
    state
        .inspected_character_candidates
        .insert(("char-1".to_owned(), "s1-front".to_owned()), r_b.id.clone());

    // 1. User is typing with a trailing space when CharacterScoringFinished arrives with #1 scoring 0.96 > #2 0.78.
    state.simple_tuning.char_name = TextEdit::new("Mira ");
    state.apply_event(AppEvent::CharacterScoringFinished {
        project_root: dir.clone(),
        work_item_id: "char-1".to_owned(),
        uses_gpu: false,
        result: Ok(crate::character_score::CharacterScoreReport {
            engine: "opencv_sface".to_owned(),
            requested_engine: project::CharacterScoringEngine::Auto,
            hero_faces_detected: 1,
            warnings: Vec::new(),
            results: vec![
                crate::character_score::CharacterScoreEntry {
                    output_id: r_a.id.clone(),
                    identity_score: Some(0.96),
                    face_detected: true,
                    face_px: 260,
                    sharpness: 0.8,
                    yaw_bucket: Some("front".to_owned()),
                    duplicate_of: None,
                    vision_score: None,
                    vision_note: None,
                },
                crate::character_score::CharacterScoreEntry {
                    output_id: r_b.id.clone(),
                    identity_score: Some(0.78),
                    face_detected: true,
                    face_px: 260,
                    sharpness: 0.75,
                    yaw_bucket: Some("front".to_owned()),
                    duplicate_of: None,
                    vision_score: None,
                    vision_note: None,
                },
                crate::character_score::CharacterScoreEntry {
                    output_id: r_s2.id.clone(),
                    identity_score: Some(0.84),
                    face_detected: true,
                    face_px: 220,
                    sharpness: 0.7,
                    yaw_bucket: Some("front".to_owned()),
                    duplicate_of: None,
                    vision_score: None,
                    vision_note: None,
                },
            ],
        }),
    });

    // Trailing space & text edit must survive untouched, and #2 must remain selected (NOT reset to #1).
    assert_eq!(state.simple_tuning.char_name.text, "Mira ");
    {
        let cfg = &state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset;
        assert!(!cfg.candidates["s1-front"][0].selected);
        assert!(cfg.candidates["s1-front"][0].promoted_anchor);
        assert!(cfg.candidates["s1-front"][1].selected);
        assert!(cfg.candidates["s2-01"][0].selected);
    }

    // 2. Render Simple Character form in Rune Runtime, toggle Skip on #2, and confirm active candidate stays pinned on #2 (not jumping to #3).
    state.workspace_editor_split_frac = 0.05;
    let mut rt = Runtime::new(
        state,
        view,
        (1280.0, 2200.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt.frame(0.0);
    // Toggle Skip on #2 via UI button
    let (kx, ky) = rt
        .find("char-keep-s1-front")
        .expect("char-keep-s1-front should render in viewport");
    rt.pointer_down(kx, ky);
    rt.pointer_up(kx, ky);
    rt.frame(1.0 / 60.0);
    assert_eq!(
        rt.state
            .inspected_character_candidates
            .get(&("char-1".to_owned(), "s1-front".to_owned()))
            .map(String::as_str),
        Some(r_b.id.as_str()),
        "toggling Skip must keep active candidate pinned on #2 instead of jumping to #3"
    );
    assert!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset
            .candidates["s1-front"]
            .iter()
            .all(|c| !c.selected)
    );

    // Explicitly promote #2 via Anchor button -> cleanly moves anchor from #1 to #2.
    let (ax, ay) = rt
        .find("char-promote-s1-front")
        .expect("char-promote-s1-front should render");
    rt.pointer_down(ax, ay);
    rt.pointer_up(ax, ay);
    rt.frame(1.0 / 60.0);
    {
        let cands = &rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset
            .candidates["s1-front"];
        assert!(!cands[0].promoted_anchor);
        assert!(cands[1].promoted_anchor);
    }

    // Re-pick #2 explicitly for LoRA via the `LoRA` / `In LoRA` button (clicking a pill only inspects/previews!).
    let (p1x, p1y) = rt
        .find("char-cand-s1-front-0")
        .expect("char-cand-s1-front-0 should render");
    rt.pointer_down(p1x, p1y);
    rt.pointer_up(p1x, p1y);
    rt.frame(1.0 / 60.0);
    // Inspecting #1 must NOT change LoRA selection (`selected` stays false across all).
    assert!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset
            .candidates["s1-front"]
            .iter()
            .all(|c| !c.selected),
        "clicking a candidate pill must only inspect/preview without changing LoRA selection"
    );

    let (p2x, p2y) = rt
        .find("char-cand-s1-front-1")
        .expect("char-cand-s1-front-1 should render");
    rt.pointer_down(p2x, p2y);
    rt.pointer_up(p2x, p2y);
    rt.frame(1.0 / 60.0);
    let (k2x, k2y) = rt
        .find("char-keep-s1-front")
        .expect("char-keep-s1-front should render");
    rt.pointer_down(k2x, k2y);
    rt.pointer_up(k2x, k2y);
    rt.frame(1.0 / 60.0);
    assert!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset
            .candidates["s1-front"][1]
            .selected,
        "clicking LoRA button must explicitly mark the inspected candidate as picked for LoRA"
    );

    // Clicking #3 to inspect/preview it must leave #2 picked for LoRA!
    let (p3x, p3y) = rt
        .find("char-cand-s1-front-2")
        .expect("char-cand-s1-front-2 should render");
    rt.pointer_down(p3x, p3y);
    rt.pointer_up(p3x, p3y);
    rt.frame(1.0 / 60.0);
    assert!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset
            .candidates["s1-front"][1]
            .selected
            && !rt.state.active_project.as_ref().unwrap().project.work_items[0]
                .tuning
                .character_dataset
                .candidates["s1-front"][2]
                .selected,
        "inspecting #3 must leave #2 picked for LoRA"
    );

    // Delete #3 directly via its per-pill remove button -> [c1, c2 ★] remain.
    let (r3x, r3y) = rt
        .find("char-cand-rm-s1-front-2")
        .expect("char-cand-rm-s1-front-2 should render");
    rt.pointer_down(r3x, r3y);
    rt.pointer_up(r3x, r3y);
    rt.frame(1.0 / 60.0);
    {
        let cands = &rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset
            .candidates["s1-front"];
        assert_eq!(cands.len(), 2);
        assert_eq!(cands[0].output_id, r_a.id);
        assert_eq!(cands[1].output_id, r_b.id);
        assert!(cands[1].promoted_anchor);
        assert!(cands[1].selected);
    }

    // Delete #1 directly via its per-pill remove button -> ONLY #1 is removed; #2 shifts down
    // to #1, stays anchored & kept, and its #1 candidate pill stays visible in the list!
    let (r1x, r1y) = rt
        .find("char-cand-rm-s1-front-0")
        .expect("char-cand-rm-s1-front-0 should render");
    rt.pointer_down(r1x, r1y);
    rt.pointer_up(r1x, r1y);
    rt.frame(1.0 / 60.0);
    {
        let cands = &rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset
            .candidates["s1-front"];
        assert_eq!(
            cands.len(),
            1,
            "deleting #1 must remove only #1 and never delete anchored #2"
        );
        assert_eq!(cands[0].output_id, r_b.id);
        assert!(cands[0].promoted_anchor);
        assert!(cands[0].selected);
    }
    assert!(
        rt.find("char-cand-s1-front-0").is_some(),
        "remaining candidate shifted to #1 must remain visible in the Candidates list"
    );
    assert!(
        dir.join("outputs/s1_a.png").is_file(),
        "dismissing a candidate in Character Studio must keep the image file on disk"
    );

    // 3. Importing a Hero image keeps WorkItemConfig active (never kicks out to WorkItemInput) and rejects video.
    rt.state.apply_event(AppEvent::AssetImported {
        project_root: dir.clone(),
        work_item_id: Some("char-1".to_owned()),
        is_audio: false,
        target_folder_id: None,
        result: Ok(vec!["assets/clip.mp4".to_owned()]),
    });
    assert!(
        rt.state.status_text.contains("image file"),
        "non-image file should be rejected on CharacterDataset"
    );
    rt.state.apply_event(AppEvent::AssetImported {
        project_root: dir.clone(),
        work_item_id: Some("char-1".to_owned()),
        is_audio: false,
        target_folder_id: None,
        result: Ok(vec!["assets/hero2.png".to_owned()]),
    });
    assert_eq!(
        rt.state.tree_selection,
        TreeSelection::WorkItemConfig("char-1".to_owned()),
        "importing a hero image must keep Character Simple Settings open"
    );

    // 4. SimpleTuningEdits::apply_to ignores hidden non-character fields like empty output_path/seed.
    rt.state.simple_tuning.output_path = TextEdit::new("");
    rt.state.simple_tuning.seed = TextEdit::new("not-a-number");
    rt.state.simple_tuning.char_trigger_word = TextEdit::new("mira7x");
    assert!(rt.state.flush_simple_edits_into_project(true).is_ok());
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset
            .trigger_word,
        "mira7x"
    );

    // 5. Deleting an output from Outputs prunes the matching candidate while leaving other shots intact.
    rt.state
        .execute_delete_output(r_s2.path.clone(), Some(r_s2.id.clone()), false);
    {
        let cfg = &rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset;
        assert!(!cfg.candidates.contains_key("s2-01"));
        assert_eq!(cfg.candidates["s1-front"].len(), 1);
        assert_eq!(cfg.candidates["s1-front"][0].output_id, r_b.id);
    }

    // 6. Incremental auto-score (`spawn_auto_score_character_dataset`) is a no-op when all
    //    existing candidates are already scored under the current engine (never re-scores anchors).
    rt.state.status_text.clear();
    rt.state
        .spawn_auto_score_character_dataset("char-1".to_owned());
    assert!(
        rt.state.status_text.is_empty(),
        "incremental auto-score must skip when all candidates are already scored for the active engine"
    );

    // Switching to FaceEmbedding clears stale Vision LLM scores when CharacterScoringFinished arrives.
    {
        let c = &mut rt.state.active_project.as_mut().unwrap().project.work_items[0]
            .tuning
            .character_dataset
            .candidates
            .get_mut("s1-front")
            .unwrap()[0];
        c.vision_score = Some(0.91);
        c.vision_note = Some("old vlm note".to_owned());
    }
    rt.state.apply_event(AppEvent::CharacterScoringFinished {
        project_root: dir.clone(),
        work_item_id: "char-1".to_owned(),
        uses_gpu: false,
        result: Ok(crate::character_score::CharacterScoreReport {
            engine: "opencv_sface".to_owned(),
            requested_engine: project::CharacterScoringEngine::FaceEmbedding,
            hero_faces_detected: 1,
            warnings: Vec::new(),
            results: vec![crate::character_score::CharacterScoreEntry {
                output_id: r_b.id.clone(),
                identity_score: None,
                face_detected: false,
                face_px: 0,
                sharpness: 0.0,
                yaw_bucket: None,
                duplicate_of: None,
                vision_score: None,
                vision_note: None,
            }],
        }),
    });
    {
        let c = &rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset
            .candidates["s1-front"][0];
        assert!(c.vision_score.is_none());
        assert!(c.vision_note.is_none());
        assert_eq!(
            c.scored_engine,
            Some(project::CharacterScoringEngine::FaceEmbedding)
        );
        assert!(c.is_scored_for(project::CharacterScoringEngine::FaceEmbedding));
        assert!(!c.is_scored_for(project::CharacterScoringEngine::VisionLlm));
    }

    // 7. Toggle conditional Stage 1 grid note and shot details across frames (verifies keyed siblings).
    rt.frame(1.0 / 60.0);
    let (gx, gy) = rt
        .find("char-stage1-grid")
        .expect("char-stage1-grid should render");
    rt.pointer_down(gx, gy);
    rt.pointer_up(gx, gy);
    rt.frame(1.0 / 60.0);
    assert!(rt.find("char-s1-grid-note").is_some());
    rt.pointer_down(gx, gy);
    rt.pointer_up(gx, gy);
    rt.frame(1.0 / 60.0);
    assert!(rt.find("char-s1-grid-note").is_none());

    let (ex, ey) = rt
        .find("char-expand-s1-front")
        .expect("char-expand-s1-front should render");
    rt.pointer_down(ex, ey);
    rt.pointer_up(ex, ey);
    rt.frame(1.0 / 60.0);
    assert!(rt.find("char-shot-details-s1-front").is_some());
    rt.pointer_down(ex, ey);
    rt.pointer_up(ex, ey);
    rt.frame(1.0 / 60.0);
    assert!(rt.find("char-shot-details-s1-front").is_none());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn story_work_item_ui_workflow_synthesis_hero_prompt_and_1to1_update() {
    let dir = std::env::temp_dir().join(format!(
        "ligma_story_ui_{}_{}",
        std::process::id(),
        project::new_uuid_v4()
    ));
    let mut handle = Project::create(&dir, "Story Studio UI").expect("create project");
    handle.project.system.local_llm.enabled = true;
    handle.project.system.local_llm.model_id = "Qwen/Qwen3-8B-GGUF".to_owned();
    handle.project.save(&dir).expect("save project");

    let state = State {
        active_project: Some(handle),
        hf_cached_models: vec![crate::hf::cache::CachedModel {
            repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
            category: crate::hf::cache::ModelCategory::ImageGeneration,
            size_bytes: 16_000_000_000,
            snapshot_count: 1,
            path: dir.clone(),
            gguf_files: Vec::new(),
            gguf_variants: Vec::new(),
            mmproj_files: Vec::new(),
            cached_weight_files: Vec::new(),
            supported: true,
            detected_adapter: Some(project::ModelAdapter::Flux2KleinKv),
            supported_categories: vec![crate::hf::cache::ModelCategory::ImageGeneration],
            incomplete: false,
            incomplete_bytes: 0,
            incomplete_blob_count: 0,
            pending_download_selection: None,
            lora: None,
        }],
        workspace_editor_split_frac: 0.22,
        ..State::default()
    };

    let mut rt = rune::Runtime::new(state, view, (1280.0, 1600.0), Env::default());
    rt.frame(1.0 / 60.0);

    // 1. Click `+ Story` in Work Items header.
    let (sx, sy) = rt
        .find("wi-add-story")
        .expect("+ Story button should render");
    rt.pointer_down(sx, sy);
    rt.pointer_up(sx, sy);
    rt.frame(1.0 / 60.0);

    let story_id = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.kind == project::WorkItemKind::Story)
        .expect("Story item should be created")
        .id
        .clone();
    assert!(rt.find("story-prose-input").is_some());
    assert!(rt.find("story-generate-char").is_some());
    assert!(rt.find("story-hero-prompt-input").is_some());

    // 2. Typing multi-paragraph prose preserves blank lines cleanly across flush & stays idle-quiet.
    let multi_para = "Paragraph one: modern Manhattan corporate law office.\n\nParagraph two: sharp focus, confident presentations, tailored blazers.";
    rt.state.simple_tuning.story_prose = rune::TextEdit::new(multi_para);
    rt.state.flush_active_editor_into_project();
    {
        let st_item = rt
            .state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .iter()
            .find(|w| w.id == story_id)
            .unwrap();
        assert_eq!(st_item.tuning.story.prose, multi_para);
        assert!(rt.state.simple_tuning.matches_item(st_item));
    }

    // 3. Apply `StoryCharacterSynthesized` -> creates 1:1 CharacterDataset + Story Bible + editable Hero prompt.
    let stage2_corp: Vec<project::CharacterShotSpec> =
        project::character_presets::build_default_shots(
            project::CharacterDomainPreset::Photorealistic,
            project::CharacterPackSize::Compact12,
            false,
        )
        .into_iter()
        .filter(|s| s.stage == project::CharacterStage::Stage2Dataset)
        .map(|mut s| {
            if s.id == "s2-01" {
                s.label = "Boardroom Focus Close-Up".to_owned();
                s.prompt_body =
                    "Tight close-up in glass-walled corner office, focused executive expression, {outfit}."
                        .to_owned();
            }
            s
        })
        .collect();
    let synth = project::StoryCharacterSynthesis {
        profile: project::StoryCharacterProfile {
            character_name: "Claire Mercer".to_owned(),
            trigger_word: "claire9k".to_owned(),
            class_token: "woman".to_owned(),
            inferred_domain: Some(project::CharacterDomainPreset::Photorealistic),
            keep_signature_outfit: Some(false),
            immutable_traits: String::new(),
            setting_summary: "Manhattan corporate law firm".to_owned(),
            expression_palette: vec![
                "composed executive focus".to_owned(),
                "confident presentation smile".to_owned(),
            ],
            environments: vec![
                "glass-walled corner office".to_owned(),
                "marble elevator lobby".to_owned(),
            ],
            outfits: vec!["wearing a tailored charcoal blazer".to_owned()],
            lighting_moods: vec!["crisp floor-to-ceiling office daylight".to_owned()],
            props_and_actions: vec!["reviewing legal briefs".to_owned()],
            signature_concepts: Vec::new(),
            hero_portrait_prompt: "Clean neutral studio portrait of a corporate executive woman."
                .to_owned(),
        },
        stage2_shots: stage2_corp,
        synthesized_shots: 12,
        fallback_shots: 0,
        defaulted_fields: vec!["Physical traits not specified".to_owned()],
    };
    rt.state.apply_event(AppEvent::StoryCharacterSynthesized {
        project_root: dir.clone(),
        story_work_item_id: story_id.clone(),
        llm_model_id: "Qwen/Qwen3-8B-GGUF".to_owned(),
        result: Ok(synth.clone()),
    });
    // Direct `rt.state` edits don't flag Rune dirty without an input event.
    rt.click("editor-mode-simple");

    assert!(rt.find("story-bible-card").is_some());
    assert!(rt.find("story-open-linked-char").is_some());
    let char_id = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.id == story_id)
        .unwrap()
        .tuning
        .story
        .linked_character_work_item_id
        .clone()
        .expect("1:1 linked Character ID should be set");
    {
        let char_wi = rt
            .state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .iter()
            .find(|w| w.id == char_id)
            .expect("linked Character work item should exist");
        assert_eq!(char_wi.kind, project::WorkItemKind::CharacterDataset);
        assert_eq!(
            char_wi.tuning.character_dataset.shots.len(),
            8 + 12 // 8 Stage 1 anchors (incl. right-facing & full-body L/R profiles) + 12 Stage 2
        );
        assert_eq!(
            char_wi
                .tuning
                .character_dataset
                .source_story_work_item_id
                .as_deref(),
            Some(story_id.as_str())
        );
    }

    // 4. User freely modifies the Hero Portrait Prompt and clicks `+ Create Hero Image ->`.
    let edited_hero = "Custom user-modified Hero portrait with warm side daylight.";
    rt.state.simple_tuning.story_hero_prompt = rune::TextEdit::new(edited_hero);
    rt.state.create_hero_image_from_story(story_id.clone());
    rt.frame(1.0 / 60.0);
    {
        let proj = &rt.state.active_project.as_ref().unwrap().project;
        let hero_id = proj
            .work_items
            .iter()
            .find(|w| w.id == story_id)
            .unwrap()
            .tuning
            .story
            .linked_hero_image_work_item_id
            .clone()
            .expect("linked Hero Image ID should be recorded");
        let hero_wi = proj.work_items.iter().find(|w| w.id == hero_id).unwrap();
        assert_eq!(hero_wi.kind, project::WorkItemKind::ImageGenerate);
        assert_eq!(hero_wi.prompt, edited_hero);
        let char_wi = proj.work_items.iter().find(|w| w.id == char_id).unwrap();
        assert!(char_wi.inputs.iter().any(|inp| matches!(
            inp,
            project::WorkInput::WorkItemOutput { work_item_id, role }
                if work_item_id == &hero_id && role == &project::InputRole::Reference
        )));
    }

    // 5. Re-synthesizing updates the SAME 1:1 Character item in place (no duplicate Character item).
    rt.state
        .select_tree_node(TreeSelection::WorkItemConfig(story_id.clone()));
    rt.state.apply_event(AppEvent::StoryCharacterSynthesized {
        project_root: dir.clone(),
        story_work_item_id: story_id.clone(),
        llm_model_id: "Qwen/Qwen3-8B-GGUF".to_owned(),
        result: Ok(synth),
    });
    rt.click("editor-mode-simple");
    let char_count = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .filter(|w| w.kind == project::WorkItemKind::CharacterDataset)
        .count();
    assert_eq!(char_count, 1, "Story -> Character must remain 1:1");

    // 6. Clicking `Open Character` renders Character Studio with the `<- Open Story` back-link pill.
    let (ox, oy) = rt
        .find("story-open-linked-char")
        .expect("story-open-linked-char button should render");
    rt.pointer_down(ox, oy);
    rt.pointer_up(ox, oy);
    rt.frame(1.0 / 60.0);
    assert!(rt.find("char-open-source-story").is_some());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn delete_unlinked_outputs_context_menu_modal_and_cleanup_flow() {
    let dir = std::env::temp_dir().join(format!(
        "ligma_unlinked_ui_{}_{}",
        std::process::id(),
        project::new_uuid_v4()
    ));
    let mut handle = Project::create(&dir, "Unlinked Cleanup UI").expect("create project");
    let folder_id = handle
        .project
        .outputs_tree
        .create_folder(None, "Char Candidates");

    let img_wi = WorkItem::new_image("img-1", "Main Image");
    let mut char_wi = WorkItem::new_character_dataset("char-1", "Elena");

    std::fs::write(dir.join("outputs/root_unlinked.png"), vec![1u8; 64]).unwrap();
    std::fs::write(dir.join("outputs/root_latest.png"), vec![2u8; 64]).unwrap();
    std::fs::write(dir.join("outputs/folder_kept.png"), vec![3u8; 64]).unwrap();
    std::fs::write(dir.join("outputs/folder_reject.png"), vec![4u8; 128]).unwrap();

    let rec_root_old = handle.project.record_output(
        "outputs/root_unlinked.png".to_owned(),
        64,
        img_wi.clone(),
        vec![],
    );
    let rec_root_latest = handle.project.record_output(
        "outputs/root_latest.png".to_owned(),
        64,
        img_wi.clone(),
        vec![],
    );
    let rec_folder_kept = handle.project.record_output_into_folder(
        "outputs/folder_kept.png".to_owned(),
        64,
        char_wi.clone(),
        vec![],
        vec![],
        None,
        Some(&folder_id),
    );
    let rec_folder_reject = handle.project.record_output_into_folder(
        "outputs/folder_reject.png".to_owned(),
        128,
        char_wi.clone(),
        vec![],
        vec![],
        None,
        Some(&folder_id),
    );
    char_wi.tuning.character_dataset.record_candidate(
        "s2-01",
        rec_folder_kept.id.clone(),
        rec_folder_kept.path.clone(),
        1,
    );
    char_wi.tuning.character_dataset.record_candidate(
        "s2-01",
        rec_folder_reject.id.clone(),
        rec_folder_reject.path.clone(),
        2,
    );
    handle.project.work_items = vec![img_wi, char_wi];
    handle.project.save(&dir).expect("save project");

    // 1. Open Outputs folder context menu -> click "Delete Unlinked Outputs..." -> confirmation modal renders.
    let mut state = State {
        active_project: Some(handle),
        ..State::default()
    };
    state.context_menu = Some(ContextMenuState {
        target: ContextMenuTarget::Folder {
            section: project::TreeSectionKind::Outputs,
            folder_id: folder_id.clone(),
        },
        x: 120.0,
        y: 220.0,
    });
    let mut rt = rune::Runtime::new(state, view, (1280.0, 900.0), Env::default());
    rt.frame(1.0 / 60.0);
    assert!(rt.find("ctx-folder-delete-unlinked").is_some());
    rt.click("ctx-folder-delete-unlinked");
    assert!(rt.find("delete-unlinked-confirm-modal").is_some());
    assert!(crate::has_blocking_modal(&rt.state));
    assert_eq!(
        rt.state
            .delete_unlinked_outputs_confirm
            .as_ref()
            .unwrap()
            .targets
            .len(),
        1
    );

    // Confirm deletion: deletes `folder_reject.png`, preserves `folder_kept.png`, `root_unlinked.png`, `root_latest.png`, and the folder itself.
    rt.click("delete-unlinked-confirm");
    assert!(rt.state.delete_unlinked_outputs_confirm.is_none());
    assert!(!dir.join("outputs/folder_reject.png").exists());
    assert!(dir.join("outputs/folder_kept.png").exists());
    assert!(dir.join("outputs/root_unlinked.png").exists());
    assert!(dir.join("outputs/root_latest.png").exists());
    {
        let proj = &rt.state.active_project.as_ref().unwrap().project;
        assert!(proj.outputs_tree.folder(&folder_id).is_some());
        let cands = &proj.work_items[1].tuning.character_dataset.candidates["s2-01"];
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].output_id, rec_folder_kept.id);
    }

    // 2. Open Outputs section header context menu -> click "Delete Unlinked Outputs..." -> deletes `root_unlinked.png` only.
    let mut state2 = rt.state;
    state2.context_menu = Some(ContextMenuState {
        target: ContextMenuTarget::SectionHeader {
            section: project::TreeSectionKind::Outputs,
        },
        x: 120.0,
        y: 220.0,
    });
    let mut rt = rune::Runtime::new(state2, view, (1280.0, 900.0), Env::default());
    rt.frame(1.0 / 60.0);
    assert!(rt.find("ctx-section-delete-unlinked").is_some());
    rt.click("ctx-section-delete-unlinked");
    assert!(rt.find("delete-unlinked-confirm-modal").is_some());
    assert_eq!(
        rt.state
            .delete_unlinked_outputs_confirm
            .as_ref()
            .unwrap()
            .targets[0]
            .1
            .as_deref(),
        Some(rec_root_old.id.as_str())
    );
    rt.click("delete-unlinked-confirm");
    assert!(!dir.join("outputs/root_unlinked.png").exists());
    assert!(dir.join("outputs/root_latest.png").exists());
    assert!(dir.join("outputs/folder_kept.png").exists());
    assert!(
        rt.state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .output_record_by_id(&rec_root_latest.id)
            .is_some()
    );

    // 3. Running cleanup again with zero unlinked outputs opens no modal and reports status.
    rt.state.request_delete_unlinked_outputs(None);
    assert!(rt.state.delete_unlinked_outputs_confirm.is_none());
    assert!(rt.state.status_text.contains("No unlinked outputs found"));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn character_concept_tags_and_model_tuning_ui_workflow() {
    let dir = std::env::temp_dir().join(format!("ligma-char-tags-ui-{}", project::new_uuid_v4()));
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    let mut proj = project::Project::new("Concept Tags UI Test");
    let mut char_wi = project::WorkItem::new_character_dataset("char-ui-1", "Mira Studio");
    char_wi.select_model(
        "black-forest-labs/FLUX.2-klein-base-9B".to_owned(),
        Some(project::ModelAdapter::Flux2KleinKv),
    );
    char_wi.inputs.push(project::WorkInput::AssetFile {
        path: "assets/hero.png".to_owned(),
        role: project::InputRole::Reference,
    });
    char_wi.tuning.character_dataset.trigger_word = "mira9k".to_owned();
    char_wi.tuning.character_dataset.class_token = "woman".to_owned();
    proj.work_items.push(char_wi);

    let mut init_state = State {
        active_project: Some(project::ProjectHandle {
            root: dir.clone(),
            project: proj,
        }),
        ..State::default()
    };
    init_state.select_tree_node(TreeSelection::WorkItemConfig("char-ui-1".to_owned()));
    init_state.sync_simple_edits_from_selection();

    // Tall viewport so Identity, Concept Tags, and Model Tuning controls are directly clickable.
    let mut rt = rune::Runtime::new(init_state, view, (1280.0, 2600.0), Env::default());
    rt.frame(1.0 / 60.0);

    // 1. Add a Concept Tag via UI button; renaming trigger_token auto-syncs default caption_phrase.
    assert!(rt.find("char-add-concept-tag").is_some());
    rt.click("char-add-concept-tag");
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset
            .concept_tags
            .len(),
        1
    );
    assert_eq!(rt.state.simple_tuning.char_concept_tags.len(), 1);
    rt.state.simple_tuning.char_concept_tags[0].trigger_token =
        rune::TextEdit::new("mira9k_sneakers");
    rt.state.simple_tuning.char_concept_tags[0].visual_description =
        rune::TextEdit::new("red canvas high-top sneakers with white toe caps");
    // Leave caption_phrase at auto-generated `wearing mira9k_item1` to verify auto-sync!
    rt.state.autosave_simple_tuning_from_edits();
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset
            .concept_tags[0]
            .caption_phrase,
        "wearing mira9k_sneakers"
    );
    assert_eq!(
        rt.state.simple_tuning.char_concept_tags[0]
            .caption_phrase
            .text,
        "wearing mira9k_sneakers"
    );
    rt.frame(1.0 / 60.0);

    assert!(rt.find("char-apply-plan-tags").is_some());
    rt.click("char-apply-plan-tags");
    let ch = &rt.state.active_project.as_ref().unwrap().project.work_items[0]
        .tuning
        .character_dataset;
    assert!(!ch.plan_needs_rebuild);
    let (s1_t, s2_t, s2_c) = ch.concept_tag_coverage("tag-1");
    assert_eq!(s1_t, 3);
    assert!(s2_t > 0 && s2_c > 0);

    // 1b. Tailoring a tagged full-body shot rewrites title AND strips conflicting shoes from
    // both generation prompts AND LoRA captions (including leaked visual descriptions).
    let tagged_fb_id = ch
        .shots
        .iter()
        .find(|s| {
            s.stage == project::CharacterStage::Stage2Dataset
                && s.concept_tag_ids.contains(&"tag-1".to_owned())
        })
        .unwrap()
        .id
        .clone();
    rt.state.apply_event(AppEvent::CharacterShotsTailored {
        project_root: dir.clone(),
        work_item_id: "char-ui-1".to_owned(),
        planned_skeleton: None,
        clear_stage2_candidates: false,
        result: Ok(vec![crate::prompt_expand::TailoredShotPatch {
            id: tagged_fb_id.clone(),
            label: "Cyberpunk Alley Stride".to_owned(),
            prompt_body: "Full-body walking shot down a rain-slicked neon alley in heavy combat boots, {outfit}.".to_owned(),
            caption_template: "{trigger}, full-body neon alley stride, wearing red canvas high-top sneakers with white toe caps, black leather boots, {outfit}".to_owned(),
            outfit_hint: "wearing a matte techwear jacket, cargo trousers, and black leather oxfords".to_owned(),
        }]),
    });
    {
        let ch_after = &rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset;
        let sh = ch_after
            .shots
            .iter()
            .find(|s| s.id == tagged_fb_id)
            .unwrap();
        assert_eq!(sh.label, "Cyberpunk Alley Stride");
        let composed = ch_after.compose_shot_prompt(
            project::ModelAdapter::Flux2KleinKv,
            "black-forest-labs/FLUX.2-klein-base-9B",
            sh,
            2,
        );
        let caption = ch_after.build_anti_bleed_caption(sh);
        assert!(composed.contains("red canvas high-top sneakers with white toe caps"));
        assert!(!composed.to_ascii_lowercase().contains("combat boots"));
        assert!(!composed.to_ascii_lowercase().contains("oxfords"));
        assert!(caption.contains("wearing mira9k_sneakers"));
        assert!(!caption.to_ascii_lowercase().contains("oxfords"));
        assert!(!caption.to_ascii_lowercase().contains("leather boots"));
        assert!(!caption.to_ascii_lowercase().contains("white toe caps"));
    }

    // 2. Toggle collapsible Model Generation Tuning card and verify negative prompt input appears for base-9B.
    assert!(rt.find("char-model-tuning-toggle").is_some());
    rt.click("char-model-tuning-toggle");
    assert!(rt.state.char_model_tuning_expanded);
    assert!(rt.find("char-mt-neg-input").is_some());
    assert!(
        rt.state
            .simple_tuning
            .char_negative_prompt
            .text
            .contains("clumped hair")
    );

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn custom_stage2_shot_count_ui_and_lora_step_scaling() {
    let dir = std::env::temp_dir().join(format!("ligma-custom-shots-{}", project::new_uuid_v4()));
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::create_dir_all(dir.join("outputs")).unwrap();
    std::fs::write(dir.join("assets/hero.png"), b"hero").unwrap();

    let mut proj = project::Project::new("Custom Shots UI Test");
    let mut char_wi = project::WorkItem::new_character_dataset("char-custom-1", "Claire Studio");
    char_wi.inputs.push(project::WorkInput::AssetFile {
        path: "assets/hero.png".to_owned(),
        role: project::InputRole::Reference,
    });
    char_wi.tuning.character_dataset.trigger_word = "claire9k".to_owned();
    char_wi.tuning.character_dataset.class_token = "woman".to_owned();
    proj.work_items.push(char_wi);

    let story_wi = project::WorkItem::new_story("story-custom-1", "Harbor Mystery");
    proj.work_items.push(story_wi);

    let mut init_state = State {
        active_project: Some(project::ProjectHandle {
            root: dir.clone(),
            project: proj,
        }),
        ..State::default()
    };
    init_state.select_tree_node(TreeSelection::WorkItemConfig("char-custom-1".to_owned()));
    init_state.sync_simple_edits_from_selection();

    let mut rt = rune::Runtime::new(init_state, view, (1280.0, 2600.0), Env::default());
    rt.frame(1.0 / 60.0);

    // 1. Selecting Custom pack reveals the Stage 2 Shots slider + Build 40 Shots button.
    assert!(rt.find("char-custom-shot-count").is_none());
    rt.click("char-pack-custom");
    assert!(rt.find("char-custom-shot-count").is_some());
    assert!(rt.find("char-build-custom-shots").is_some());
    assert!(rt.find("char-custom-shot-count-advisory").is_none());

    rt.click("char-build-custom-shots");
    {
        let ch = &rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset;
        assert_eq!(ch.pack_size, project::CharacterPackSize::Custom);
        assert_eq!(ch.custom_shot_count, 40);
        assert_eq!(ch.stage2_shot_count(), 40);
        assert_eq!(ch.shots.len(), 48);
    }
    // Once current Stage 2 count matches the slider, the default-slot resize button hides
    // so it cannot be confused with `Rewrite All Shots (LLM)...`.
    assert!(rt.find("char-build-custom-shots").is_none());

    // 2. Incrementing Stage 2 Shots past 48 via slider '+' displays the likeness-dilution advisory.
    for _ in 0..5 {
        rt.click("char-custom-shot-count-inc");
    }
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset
            .custom_shot_count,
        50
    );
    assert!(rt.find("char-custom-shot-count-advisory").is_some());

    // 3. Story form also exposes Custom pack with Stage 2 Shots slider.
    rt.state
        .select_tree_node(TreeSelection::WorkItemConfig("story-custom-1".to_owned()));
    rt.state.sync_simple_edits_from_selection();
    rt.frame(1.0 / 60.0);
    assert!(rt.find("story-custom-shot-count").is_none());
    rt.click("story-pack-custom");
    assert!(rt.find("story-custom-shot-count").is_some());
    assert_eq!(
        rt.state.active_project.as_ref().unwrap().project.work_items[1]
            .tuning
            .story
            .target_stage2_shot_count(),
        40
    );

    // 4. Exporting 40 selected images into a new linked + LoRA scales training steps to 1400.
    {
        let h = rt.state.active_project.as_mut().unwrap();
        let ch = &mut h.project.work_items[0].tuning.character_dataset;
        let s2_ids: Vec<String> = ch
            .shots
            .iter()
            .filter(|s| s.stage == project::CharacterStage::Stage2Dataset)
            .take(39)
            .map(|s| s.id.clone())
            .collect();
        for (i, sid) in s2_ids.into_iter().enumerate() {
            let rel = format!("outputs/s2_{i:02}.png");
            std::fs::write(dir.join(&rel), b"img").unwrap();
            ch.candidates.insert(
                sid,
                vec![project::CharacterCandidateMetrics {
                    output_id: format!("out-{i}"),
                    rel_path: rel,
                    seed: 200 + i as u64,
                    selected: true,
                    ..Default::default()
                }],
            );
        }
    }
    rt.state
        .create_or_update_lora_from_character("char-custom-1".to_owned());
    let lora_wi = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.kind == project::WorkItemKind::LoraTrain)
        .expect("linked LoRA item should be created");
    assert_eq!(lora_wi.inputs.len(), 40);
    assert_eq!(lora_wi.tuning.lora_train.steps, 1400);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn apple_silicon_resource_monitor_renders_gmem_and_gpu_without_shift() {
    use crate::hardware::{GpuBackend, HardwareProfile, HardwareTier, SystemUsageSnapshot};

    let env = Env {
        system_dark: true,
        scale: 2.0,
    };

    let init_state = State {
        active_project: Some(ProjectHandle {
            root: PathBuf::from("/tmp/ligma-test-apple-silicon-monitor"),
            project: Project::new("Apple Silicon Monitor"),
        }),
        hardware: Some(HardwareProfile {
            backend: GpuBackend::Mps,
            gpu_name: Some("Apple M5 Max".to_owned()),
            vram_mb: 98_304,
            system_ram_mb: 131_072,
            compute_cap: None,
            supports_bf16: true,
            supports_fp8: false,
            unified_memory: true,
            tier: HardwareTier::Workstation,
        }),
        system_usage: SystemUsageSnapshot {
            sampled: true,
            cpu_pct: 4.0,
            ram_used_mb: 8_192,
            ram_total_mb: 131_072,
            gpu_util_pct: Some(5.0),
            vram_used_mb: Some(2_048),
            vram_total_mb: Some(98_304),
        },
        ..State::default()
    };

    let mut rt = Runtime::new(init_state, view, (1120.0, 720.0), env);
    rt.frame(0.0);

    let cpu_before = rt.find("res-cpu").expect("res-cpu pill");
    let ram_before = rt.find("res-ram").expect("res-ram pill");
    let gpu_before = rt.find("res-gpu").expect("res-gpu pill");
    let gmem_before = rt.find("res-vram").expect("res-vram (GMEM) pill");
    let a11y_json = rt.accessibility_json().to_string();
    assert!(
        a11y_json.contains("GMEM"),
        "Apple Silicon unified memory monitor should label GPU memory pill as GMEM"
    );

    rt.state.system_usage = SystemUsageSnapshot {
        sampled: true,
        cpu_pct: 100.0,
        ram_used_mb: 127_488,
        ram_total_mb: 131_072,
        gpu_util_pct: Some(98.0),
        vram_used_mb: Some(98_099),
        vram_total_mb: Some(98_304),
    };
    rt.frame(0.016);

    let cpu_after = rt.find("res-cpu").unwrap();
    let ram_after = rt.find("res-ram").unwrap();
    let gpu_after = rt.find("res-gpu").unwrap();
    let gmem_after = rt.find("res-vram").unwrap();
    assert!((cpu_before.0 - cpu_after.0).abs() < 0.5);
    assert!((ram_before.0 - ram_after.0).abs() < 0.5);
    assert!((gpu_before.0 - gpu_after.0).abs() < 0.5);
    assert!((gmem_before.0 - gmem_after.0).abs() < 0.5);
}

#[test]
fn escape_dismisses_overlays_in_strict_z_order() {
    use crate::app::state::{
        ActiveRenameTarget, AttachCharacterShotModalState, AttachCharacterShotTab,
        ContextMenuState, ContextMenuTarget, DeleteAssetConfirmState, DeleteFolderConfirmState,
        DeleteHfVariantConfirmState, DeleteMultiConfirmState, DeleteOutputConfirmState,
        DeleteProjectConfirmState, DeleteUnlinkedOutputsConfirmState, DeleteWorkItemConfirmState,
        GenerateVariationsModalState, ModelChangeConfirmState, PreflightPromptState,
        PreflightRunTarget, RestoreOutputModalState, RewriteCharacterShotsConfirmState,
    };
    use rune::{Key, KeyEvent, Mods};

    let env = Env {
        system_dark: true,
        scale: 1.0,
    };
    let mut proj = Project::new("Escape Order");
    proj.work_items
        .push(WorkItem::new_image("img-1", "Hero Shot"));
    let init_state = State {
        active_project: Some(ProjectHandle {
            root: PathBuf::from("/workspace/esc-order"),
            project: proj,
        }),
        notice_modal: Some(("Notice".to_owned(), "Body".to_owned())),
        delete_project_confirm: Some(DeleteProjectConfirmState {
            name: "P".to_owned(),
            path: PathBuf::from("/workspace/p"),
        }),
        delete_work_item_confirm: Some(DeleteWorkItemConfirmState {
            work_item_id: "img-1".to_owned(),
            work_item_name: "Hero Shot".to_owned(),
            dependent_ids: Vec::new(),
            dependent_names: Vec::new(),
        }),
        delete_output_confirm: Some(DeleteOutputConfirmState {
            rel_path: "outputs/a.png".to_owned(),
            output_record_id: Some("out-1".to_owned()),
            dont_ask_again: false,
        }),
        delete_asset_confirm: Some(DeleteAssetConfirmState {
            rel_path: "assets/a.png".to_owned(),
            dont_ask_again: false,
        }),
        delete_folder_confirm: Some(DeleteFolderConfirmState {
            section: crate::project::TreeSectionKind::Assets,
            folder_id: "f-1".to_owned(),
            folder_name: "F".to_owned(),
            descendant_item_count: 1,
            descendant_folder_count: 0,
        }),
        delete_multi_confirm: Some(DeleteMultiConfirmState {
            section: crate::project::TreeSectionKind::Assets,
            keys: vec!["assets/a.png".to_owned()],
            display_names: vec!["a.png".to_owned()],
        }),
        delete_unlinked_outputs_confirm: Some(DeleteUnlinkedOutputsConfirmState {
            scope_label: "Outputs".to_owned(),
            targets: vec![("outputs/a.png".to_owned(), None)],
            display_names: vec!["a.png".to_owned()],
            total_bytes: 10,
            linked_kept_count: 0,
        }),
        rewrite_character_shots_confirm: Some(RewriteCharacterShotsConfirmState {
            work_item_id: "img-1".to_owned(),
            character_name: "Hero Shot".to_owned(),
            theme: "noir".to_owned(),
            target_count: 20,
            existing_stage2_candidates: 2,
            plan_summary: "20 Stage 2 shots".to_owned(),
            clear_stage2_candidates: true,
        }),
        attach_character_shot_modal: Some(AttachCharacterShotModalState {
            work_item_id: "img-1".to_owned(),
            shot_id: "s1-front".to_owned(),
            shot_label: "Front".to_owned(),
            tab: AttachCharacterShotTab::Outputs,
        }),
        model_change_confirm: Some(ModelChangeConfirmState {
            work_item_id: "img-1".to_owned(),
            work_item_name: "Hero Shot".to_owned(),
            is_audio: false,
            from_model_id: "old".to_owned(),
            to_model_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
            detected_adapter: None,
            dont_ask_again: false,
        }),
        restore_output_modal: Some(RestoreOutputModalState {
            record_id: "r1".to_owned(),
            output_name: "a.png".to_owned(),
            make_default: false,
        }),
        variations_modal: Some(GenerateVariationsModalState {
            work_item_id: "img-1".to_owned(),
            work_item_name: "Hero Shot".to_owned(),
            num_images_per_prompt: 1,
            audio_enabled: false,
            output_uses_uuid: true,
            error: None,
        }),
        new_project_modal_open: true,
        clear_outputs_modal_open: true,
        hf_confirm_delete: Some(CachedModel {
            repo_id: "org/repo".to_owned(),
            category: ModelCategory::ImageGeneration,
            size_bytes: 1,
            snapshot_count: 1,
            path: PathBuf::from("/cache/repo"),
            gguf_files: Vec::new(),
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
        }),
        hf_confirm_delete_variant: Some(DeleteHfVariantConfirmState {
            model: CachedModel {
                repo_id: "org/repo".to_owned(),
                category: ModelCategory::LocalInference,
                size_bytes: 1,
                snapshot_count: 1,
                path: PathBuf::from("/cache/repo"),
                gguf_files: Vec::new(),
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
            variant_label: "Q4_K_M".to_owned(),
            files: vec!["model-Q4_K_M.gguf".to_owned()],
            size_bytes: 1,
        }),
        preflight_modal: Some(PreflightPromptState {
            target: PreflightRunTarget::WorkItemIds(vec!["img-1".to_owned()]),
            warnings: Vec::new(),
            missing_deps: false,
            auto_adjust_preview: Vec::new(),
            has_unadjustable_critical: false,
        }),
        tour_open: true,
        context_menu: Some(ContextMenuState {
            target: ContextMenuTarget::WorkItem {
                work_item_id: "img-1".to_owned(),
            },
            x: 10.0,
            y: 10.0,
        }),
        open_dropdown: Some("dd-test".to_owned()),
        active_rename: Some(ActiveRenameTarget::WorkItem("img-1".to_owned())),
        active_menu: Some(MenuTab::Settings),
        ..State::default()
    };
    let mut rt = Runtime::new(init_state, view, (1120.0, 720.0), env);
    rt.state.selected_assets.insert("assets/a.png".to_owned());
    rt.frame(0.0);

    let esc = KeyEvent {
        key: Key::Escape,
        mods: Mods::default(),
    };
    let send_esc = |rt: &mut Runtime<State>| {
        let mut tx = rune::Tx::default();
        assert!(crate::on_key(&mut rt.state, &esc, &mut tx));
        rt.frame(0.0);
    };
    type OverlayCheck = (&'static str, fn(&State) -> bool);
    let assert_order: Vec<OverlayCheck> = vec![
        ("notice_modal", |s| s.notice_modal.is_some()),
        ("delete_project_confirm", |s| {
            s.delete_project_confirm.is_some()
        }),
        ("delete_work_item_confirm", |s| {
            s.delete_work_item_confirm.is_some()
        }),
        ("delete_output_confirm", |s| {
            s.delete_output_confirm.is_some()
        }),
        ("delete_asset_confirm", |s| s.delete_asset_confirm.is_some()),
        ("delete_folder_confirm", |s| {
            s.delete_folder_confirm.is_some()
        }),
        ("delete_multi_confirm", |s| s.delete_multi_confirm.is_some()),
        ("delete_unlinked_outputs_confirm", |s| {
            s.delete_unlinked_outputs_confirm.is_some()
        }),
        ("rewrite_character_shots_confirm", |s| {
            s.rewrite_character_shots_confirm.is_some()
        }),
        ("attach_character_shot_modal", |s| {
            s.attach_character_shot_modal.is_some()
        }),
        ("model_change_confirm", |s| s.model_change_confirm.is_some()),
        ("restore_output_modal", |s| s.restore_output_modal.is_some()),
        ("variations_modal", |s| s.variations_modal.is_some()),
        ("new_project_modal_open", |s| s.new_project_modal_open),
        ("clear_outputs_modal_open", |s| s.clear_outputs_modal_open),
        ("hf_confirm_delete", |s| s.hf_confirm_delete.is_some()),
        ("hf_confirm_delete_variant", |s| {
            s.hf_confirm_delete_variant.is_some()
        }),
        ("preflight_modal", |s| s.preflight_modal.is_some()),
        ("tour_open", |s| s.tour_open),
        ("context_menu", |s| s.context_menu.is_some()),
        ("open_dropdown", |s| s.open_dropdown.is_some()),
        ("active_rename", |s| s.active_rename.is_some()),
        ("active_menu", |s| s.active_menu.is_some()),
        ("selected_assets", |s| !s.selected_assets.is_empty()),
    ];

    for (idx, (label, is_open)) in assert_order.iter().enumerate() {
        assert!(is_open(&rt.state), "{label} should be open before Escape");
        send_esc(&mut rt);
        assert!(!is_open(&rt.state), "{label} should close on Escape");
        if let Some((next_label, next_open)) = assert_order.get(idx + 1) {
            assert!(
                next_open(&rt.state),
                "{next_label} should stay open after closing {label}"
            );
        }
    }
}

#[test]
fn sync_live_editor_state_preserves_dirty_edits_and_reverts_readonly_fields() {
    let mut proj = Project::new("Sync Test");
    let mut wi = WorkItem::new_image("img-1", "Hero");
    wi.prompt = "initial prompt".to_owned();
    wi.expanded_prompt = Some("expanded read-only".to_owned());
    proj.work_items.push(wi);

    let mut s = State {
        active_project: Some(ProjectHandle {
            root: PathBuf::from("/workspace/sync-test"),
            project: proj,
        }),
        ..State::default()
    };

    s.select_tree_node(TreeSelection::WorkItemExpandedPrompt("img-1".to_owned()));
    assert!(!s.sync_live_editor_state());

    s.editor_text = TextEdit::new("tampered text");
    assert!(s.sync_live_editor_state());
    assert_eq!(s.editor_text.text, "expanded read-only");
    assert!(!s.sync_live_editor_state());

    s.select_tree_node(TreeSelection::WorkItemPrompt("img-1".to_owned()));
    assert!(!s.sync_live_editor_state());
    s.editor_text = TextEdit::new("updated user prompt");
    assert!(s.sync_live_editor_state());
    assert_eq!(
        s.active_project.as_ref().unwrap().project.work_items[0].prompt,
        "updated user prompt"
    );
    assert!(s.project_dirty);
    assert!(!s.sync_live_editor_state());
}

#[test]
fn all_scenes_render_with_zero_rune_layout_warnings() {
    let env = Env {
        system_dark: true,
        scale: 2.0,
    };
    let mut failures = Vec::new();
    for (name, setup_fn) in crate::scenes::SCENES {
        let mut s = State::default();
        setup_fn(&mut s);
        let mut rt = Runtime::new(s, view, (1120.0, 720.0), env);
        rt.frame(0.0);
        rt.frame(0.016);
        let warnings = rt.key_warnings().unwrap_or(&[]);
        if !warnings.is_empty() {
            failures.push(format!("{name}: {warnings:?}"));
        }
    }
    assert!(
        failures.is_empty(),
        "Scenes emitted Rune key warnings:\n{}",
        failures.join("\n")
    );
}

#[test]
fn character_destructive_llm_rewrite_shot_reuse_inline_edit_and_multiconcept_lora_handoff() {
    let dir = std::env::temp_dir().join(format!("ligma-char-qol-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut handle = Project::create(&dir, "Character QoL").unwrap();
    std::fs::create_dir_all(dir.join("outputs")).unwrap();
    std::fs::create_dir_all(dir.join("assets")).unwrap();
    std::fs::write(dir.join("outputs/reused_out.png"), b"out-bytes").unwrap();
    std::fs::write(dir.join("assets/reused_asset.png"), b"asset-bytes").unwrap();
    std::fs::write(dir.join("assets/shoe_ref.png"), b"shoe-ref-bytes").unwrap();

    let reused_rec = handle.project.record_output(
        "outputs/reused_out.png".to_owned(),
        9,
        WorkItem::new_image("img-prev", "Previous Hero"),
        Vec::new(),
    );

    let mut ch_wi = WorkItem::new_character_dataset("char-qol", "Elena");
    ch_wi.tuning.character_dataset.character_name = "Elena".to_owned();
    ch_wi.tuning.character_dataset.trigger_word = "elena9k".to_owned();
    ch_wi.tuning.character_dataset.class_token = "woman".to_owned();
    ch_wi.tuning.character_dataset.theme_hint = "cyberpunk neon courier".to_owned();
    let tag_id = ch_wi.tuning.character_dataset.add_concept_tag();
    let sec_tok = {
        let tag = ch_wi
            .tuning
            .character_dataset
            .concept_tags
            .iter_mut()
            .find(|t| t.id == tag_id)
            .unwrap();
        tag.label = "Neon Sneakers".to_owned();
        tag.visual_description = "neon cyan high-top sneakers".to_owned();
        tag.scope = project::ConceptVisibilityScope::FullBody;
        tag.reference_input = Some(project::WorkInput::AssetFile {
            path: "assets/shoe_ref.png".to_owned(),
            role: project::InputRole::Reference,
        });
        tag.include_ref_in_lora = true;
        tag.caption_phrase = format!("wearing {}", tag.trigger_token);
        tag.trigger_token.clone()
    };
    ch_wi
        .tuning
        .character_dataset
        .assign_concept_tags_to_shots();
    // Seed a Stage 1 anchor and a Stage 2 candidate before destructive rewrite.
    ch_wi.tuning.character_dataset.record_candidate(
        "s1-front",
        "out-s1".to_owned(),
        "outputs/reused_out.png".to_owned(),
        101,
    );
    ch_wi.tuning.character_dataset.record_candidate(
        "s2-01",
        "out-s2-old".to_owned(),
        "outputs/reused_out.png".to_owned(),
        201,
    );
    handle.project.work_items.push(ch_wi);

    let mut rt = Runtime::new(
        State {
            active_project: Some(handle),
            workspace_editor_split_frac: 0.15,
            ..State::default()
        },
        view,
        (1280.0, 1600.0),
        Env {
            system_dark: true,
            scale: 1.0,
        },
    );
    rt.state
        .select_tree_node(TreeSelection::WorkItemConfig("char-qol".to_owned()));
    rt.frame(0.0);

    // 1. Concept-only rewrite confirm works even when Scene Theme is blank, and explicit theme takes precedence.
    rt.state.simple_tuning.char_theme_hint = TextEdit::new("");
    rt.state.active_project.as_mut().unwrap().project.work_items[0]
        .tuning
        .character_dataset
        .theme_hint
        .clear();
    rt.state
        .open_rewrite_character_shots_confirm("char-qol".to_owned());
    let concept_modal =
        rt.state.rewrite_character_shots_confirm.as_ref().expect(
            "rewrite confirm modal should open with concept tags even without explicit theme",
        );
    assert!(concept_modal.theme.contains("Neon Sneakers"));
    rt.state.rewrite_character_shots_confirm = None;

    rt.state.simple_tuning.char_theme_hint = TextEdit::new("cyberpunk neon courier");
    rt.state
        .open_rewrite_character_shots_confirm("char-qol".to_owned());
    let modal = rt
        .state
        .rewrite_character_shots_confirm
        .as_ref()
        .expect("rewrite confirm modal should open");
    assert_eq!(modal.theme, "cyberpunk neon courier");
    assert_eq!(modal.existing_stage2_candidates, 1);
    assert!(modal.clear_stage2_candidates);
    assert!(modal.plan_summary.contains("Detail"));
    rt.frame(0.0);

    // 2. Applying destructive CharacterShotsTailored replaces Stage 2 with planned skeleton,
    //    preserves Stage 1 anchors, and clears old Stage 2 candidates when requested.
    let skeleton = project::character_presets::plan_tailored_stage2_skeleton(
        16,
        &rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset
            .concept_tags,
    );
    let patches: Vec<crate::prompt_expand::TailoredShotPatch> = skeleton
        .iter()
        .map(|s| crate::prompt_expand::TailoredShotPatch {
            id: s.id.clone(),
            label: format!("Neon {}", s.id),
            prompt_body: format!("Tailored neon shot {}, {{outfit}}.", s.id),
            caption_template: format!("{{trigger}}, tailored neon shot {}, {{outfit}}", s.id),
            outfit_hint: "wearing a matte charcoal bomber jacket and dark cargos".to_owned(),
        })
        .collect();
    rt.state.rewrite_character_shots_confirm = None;
    rt.state.apply_event(AppEvent::CharacterShotsTailored {
        project_root: dir.clone(),
        work_item_id: "char-qol".to_owned(),
        planned_skeleton: Some(skeleton.clone()),
        clear_stage2_candidates: true,
        result: Ok(patches),
    });
    {
        let cfg = &rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset;
        assert_eq!(cfg.stage2_shot_count(), 16);
        assert!(cfg.candidates.contains_key("s1-front"));
        assert!(!cfg.candidates.contains_key("s2-01"));
        assert!(
            cfg.shots
                .iter()
                .any(|s| s.category == project::CharacterShotCategory::AccessoryDetail)
        );
    }

    // 3. Reusing existing Outputs & Assets on shots via drag-and-drop and modal.
    rt.state.attach_dropped_item_to_character_shot(
        "char-qol",
        "s2-01",
        &LigmaDragItem::Output {
            output_id: Some(reused_rec.id.clone()),
            rel_path: reused_rec.path.clone(),
        },
    );
    rt.state.attach_dropped_item_to_character_shot(
        "char-qol",
        "s2-02",
        &LigmaDragItem::Asset {
            rel_path: "assets/reused_asset.png".to_owned(),
        },
    );
    {
        let cfg = &rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset;
        assert_eq!(cfg.candidates["s2-01"].len(), 1);
        assert!(cfg.candidates["s2-01"][0].selected);
        assert!(cfg.manually_curated_shots.contains("s2-01"));
        assert_eq!(cfg.candidates["s2-02"].len(), 1);
        assert_eq!(
            cfg.candidates["s2-02"][0].rel_path,
            "assets/reused_asset.png"
        );
    }

    // Open Attach modal and verify it renders cleanly with zero layout warnings.
    rt.state
        .open_attach_character_shot_modal("char-qol".to_owned(), "s2-03".to_owned());
    rt.frame(0.0);
    assert!(rt.state.attach_character_shot_modal.is_some());
    assert!(rt.state.attach_output_to_character_shot(
        "char-qol",
        "s2-03",
        Some(reused_rec.id.clone()),
        reused_rec.path.clone(),
    ));
    rt.state.attach_character_shot_modal = None;

    // 4. Inline shot editing persists automatically via flush_active_editor_into_project().
    rt.state.toggle_expanded_character_shot("char-qol", "s2-01");
    rt.frame(0.0);
    if let Some(edits) = rt.state.expanded_shot_edits.as_mut() {
        edits.label = TextEdit::new("Custom Rain Overpass");
        edits.prompt_body = TextEdit::new("Walking across a wet neon overpass, {outfit}.");
        edits.outfit_hint = TextEdit::new("wearing a waxed slate trench");
    }
    rt.state.flush_active_editor_into_project();
    {
        let cfg = &rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .tuning
            .character_dataset;
        let s = cfg.shots.iter().find(|s| s.id == "s2-01").unwrap();
        assert_eq!(s.label, "Custom Rain Overpass");
        assert!(s.prompt_body.contains("wet neon overpass"));
        assert_eq!(s.outfit_hint, "wearing a waxed slate trench");
    }

    // 5. Multi-concept `+ LoRA` handoff applies 1024px / r32 / α32 / scaled steps,
    //    exports concept ref photo with standalone product caption, and carries secondary_triggers.
    rt.state
        .create_or_update_lora_from_character("char-qol".to_owned());
    let lora_wi = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.kind == project::WorkItemKind::LoraTrain)
        .expect("LoRA work item should be created")
        .clone();
    assert_eq!(lora_wi.tuning.lora_train.resolution, 1024);
    assert_eq!(lora_wi.tuning.lora_train.rank, 32);
    assert_eq!(lora_wi.tuning.lora_train.alpha, 32);
    assert!(lora_wi.tuning.lora_train.steps >= 1200);
    assert_eq!(
        lora_wi.tuning.lora_train.secondary_triggers,
        vec![sec_tok.clone()]
    );
    assert!(
        lora_wi
            .tuning
            .lora_train
            .sample_prompt
            .to_ascii_lowercase()
            .contains("full-body")
            && lora_wi.tuning.lora_train.sample_prompt.contains(&sec_tok)
    );
    assert!(
        lora_wi.inputs.iter().any(|inp| matches!(
            inp,
            project::WorkInput::AssetFile { path, .. } if path == "assets/shoe_ref.png"
        )),
        "concept tag reference_input should be exported into LoRA inputs"
    );
    assert!(
        lora_wi
            .input_descriptions
            .iter()
            .any(|d| d.contains(&sec_tok) && !d.contains("elena9k")),
        "exported concept ref should receive a standalone product caption without primary character trigger"
    );

    // 6. Downstream Image work item carries secondary_triggers OFF by default and toggles via chip.
    let lora_out_rel = lora_wi.output_path.clone();
    rt.state
        .active_project
        .as_mut()
        .unwrap()
        .project
        .record_output(lora_out_rel.clone(), 1024, lora_wi.clone(), Vec::new());
    rt.state.create_image_work_item_for_lora(lora_out_rel);
    let img_id = rt
        .state
        .active_project
        .as_ref()
        .unwrap()
        .project
        .work_items
        .iter()
        .find(|w| w.kind == project::WorkItemKind::ImageGenerate)
        .expect("Image work item should be created")
        .id
        .clone();
    // Ensure a LoRA-capable model is selected on the image work item so the LoRA card renders.
    if let Some(img) = rt
        .state
        .active_project
        .as_mut()
        .unwrap()
        .project
        .work_items
        .iter_mut()
        .find(|w| w.id == img_id)
    {
        img.adapter = project::ModelAdapter::Flux2KleinKv;
        img.model_id = "black-forest-labs/FLUX.2-klein-9b-kv".to_owned();
    }
    rt.state
        .select_tree_node(TreeSelection::WorkItemConfig(img_id.clone()));
    rt.frame(0.0);
    {
        let img = rt
            .state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .iter()
            .find(|w| w.id == img_id)
            .unwrap();
        assert_eq!(
            img.tuning.loras[0].secondary_triggers,
            vec![sec_tok.clone()]
        );
        assert!(img.tuning.loras[0].active_secondary_triggers.is_empty());
    }
    rt.click("wi-lora-sec-trig-0-0");
    rt.frame(0.0);
    {
        let img = rt
            .state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .iter()
            .find(|w| w.id == img_id)
            .unwrap();
        assert_eq!(
            img.tuning.loras[0].active_secondary_triggers,
            vec![sec_tok.clone()]
        );
    }
    rt.click("wi-lora-sec-trig-0-0");
    rt.frame(0.0);
    {
        let img = rt
            .state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .iter()
            .find(|w| w.id == img_id)
            .unwrap();
        assert!(img.tuning.loras[0].active_secondary_triggers.is_empty());
    }

    let _ = std::fs::remove_dir_all(&dir);
}
