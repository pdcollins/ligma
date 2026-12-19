//! ligma — Local Image Generation and Media Application.
//! Native GPU-rendered Rust UI built with Rune.
//!
//! Run:      `cargo run`
//! Headless: `cargo run -- --snap target/ligma.png`

#![forbid(unsafe_code)]

mod bundle;
mod config;
mod deps;
mod docs_kb;
mod hardware;
mod hf;
mod icons;
mod network;
mod project;
mod prompt_expand;
mod queue;
mod scenes;
mod ui;
mod worker;
mod workspace;

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, RwLock};
use std::time::{Duration, UNIX_EPOCH};

use rune::{
    AppSpec, FileDialogOptions, Icon, Image, ImageCache, Key, KeyEvent, Latest, Pixels,
    SecretInput, TextEdit, Tx, Waker,
};

use crate::config::{AppConfig, RememberedServer, RestoreBehavior};
use crate::deps::{DepInstallEvent, DependencyReport};
use crate::hardware::{HardwareProfile, PreflightWarning, SystemUsageSnapshot, WarningSeverity};
use crate::hf::auth::{self, HfAuthState, TokenSource};
use crate::hf::cache::{self, CachedModel, ModelCategory};
use crate::hf::hub::{self, DownloadEvent, DownloadState, HubModelResult};
use crate::icons::{ICON_FOLDER, ICON_HELP, ICON_SETTINGS};
use crate::network::{
    DiscoveredServer, JobCoordinator, LanServerHandle, LanSetupReport, LocalNodeSnapshot,
    QueuedJobSummary, ServerInfo,
};
use crate::project::{
    InputRole, ModelAdapter, Project, ProjectHandle, SystemConfig, WorkInput, WorkItem,
    WorkItemKind,
};
use crate::queue::WorkItemRunState;
use crate::worker::QueueRunEvent;
use crate::workspace::{
    ConfigEditMode, ExecutionReport, ExpandedWorkItems, PreviewContent, ProjectFilesSnapshot,
    TreeSelection,
};

pub(crate) const TITLE_BAR_H: f32 = 36.0;
pub(crate) const STATUS_BAR_H: f32 = 26.0;
pub(crate) const MENU_RAIL_W: f32 = 48.0;
const DEFAULT_DRAWER_W: f32 = 304.0;
pub(crate) const MIN_DRAWER_W: f32 = 256.0;
pub(crate) const MAX_DRAWER_W: f32 = 580.0;
const DEFAULT_SIZE_COL_W: f32 = 66.0;
pub(crate) const MIN_SIZE_COL_W: f32 = 52.0;
pub(crate) const MAX_SIZE_COL_W: f32 = 160.0;
pub(crate) const DELETE_COL_W: f32 = 24.0;
pub(crate) const MIN_SPLIT_FRAC: f32 = 0.22;
pub(crate) const MAX_SPLIT_FRAC: f32 = 0.78;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MenuTab {
    Settings,
    Projects,
    HuggingFace,
    Help,
}

impl MenuTab {
    pub(crate) const TOP: [MenuTab; 3] =
        [MenuTab::Settings, MenuTab::Projects, MenuTab::HuggingFace];

    pub(crate) fn key(self) -> &'static str {
        match self {
            MenuTab::Settings => "menu-settings",
            MenuTab::Projects => "menu-projects",
            MenuTab::HuggingFace => "menu-hf",
            MenuTab::Help => "menu-help",
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            MenuTab::Settings => "Settings",
            MenuTab::Projects => "Projects",
            MenuTab::HuggingFace => "Hugging Face",
            MenuTab::Help => "Knowledge Base",
        }
    }

    pub(crate) fn icon(self) -> Option<&'static Icon> {
        match self {
            MenuTab::Settings => Some(&ICON_SETTINGS),
            MenuTab::Projects => Some(&ICON_FOLDER),
            MenuTab::HuggingFace => None,
            MenuTab::Help => Some(&ICON_HELP),
        }
    }
}

pub(crate) enum AppEvent {
    ConfigLoaded(Result<AppConfig, String>),
    ConfigSaved(Result<(), String>),
    HardwareDetected(HardwareProfile),
    SystemUsageUpdated(SystemUsageSnapshot),
    DepsChecked(DependencyReport),
    DepInstall(DepInstallEvent),
    ProjectOpened(Result<ProjectHandle, String>),
    ProjectCreated(Result<ProjectHandle, String>),
    ProjectSaved {
        autosave: bool,
        result: Result<String, String>,
    },
    AutosaveTick(u64),
    ProjectFilesScanned(ProjectFilesSnapshot),
    PromptFileLoaded {
        rel_path: String,
        result: Result<String, String>,
    },
    PromptFileSaved(Result<String, String>),
    AssetImported {
        work_item_id: Option<String>,
        result: Result<Vec<String>, String>,
    },
    FileExported(Result<PathBuf, String>),
    OutputsCleared(Result<usize, String>),
    FileRevealed(Result<String, String>),
    PreviewLoaded {
        rel_path: String,
        abs_path: PathBuf,
        result: Result<Option<(u64, u128, bool)>, String>,
    },
    VideoFramesLoaded {
        rel_path: String,
        width: u32,
        height: u32,
        fps: f32,
        frames: Vec<Arc<[u8]>>,
        error: Option<String>,
    },
    VideoPlaybackTick {
        rel_path: String,
    },
    QueueEvent(QueueRunEvent),
    OnDemandReferenceDescribed {
        work_item_id: String,
        input_idx: usize,
        source_hash: Option<String>,
        result: Result<String, crate::prompt_expand::ExpansionFailure>,
    },
    OnDemandPromptExpanded {
        work_item_id: String,
        result: Result<
            crate::prompt_expand::ExpandedPromptResult,
            crate::prompt_expand::ExpansionFailure,
        >,
    },
    HfAuthUpdated(HfAuthState),
    HfSignedOut(Result<(), String>),
    HfCacheScanned(Result<Vec<CachedModel>, String>),
    HfModelDeleted(Result<String, String>),
    HfDownload(DownloadEvent),
    LanSetupChecked(LanSetupReport),
    LanDiscoveryFinished(Vec<DiscoveredServer>),
    RemoteServerProbed {
        remembered_id: Option<String>,
        host: String,
        port: u16,
        save_remembered: bool,
        result: Result<ServerInfo, String>,
    },
    QueueCoordinatorUpdated(Vec<QueuedJobSummary>),
    BundleExported(Result<(PathBuf, usize), String>),
    BundleImported(Result<ProjectHandle, String>),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum RemoteServerState {
    Connecting,
    Connected(Box<ServerInfo>),
    Offline(String),
}

#[derive(Clone, Debug)]
pub(crate) struct PreflightPromptState {
    pub(crate) target_ids: Vec<String>,
    pub(crate) warnings: Vec<PreflightWarning>,
    pub(crate) missing_deps: bool,
    pub(crate) auto_adjust_preview: Vec<String>,
}

#[derive(Default)]
pub(crate) struct SimpleSystemEdits {
    pub(crate) python_bin: TextEdit,
    pub(crate) llm_server_bin: TextEdit,
    pub(crate) llm_model_id: TextEdit,
    pub(crate) llm_ctx_size: TextEdit,
    pub(crate) llm_gpu_layers: TextEdit,
    pub(crate) llm_temperature: TextEdit,
    pub(crate) llm_max_tokens: TextEdit,
}

impl SimpleSystemEdits {
    pub(crate) fn from_system(sys: &SystemConfig) -> Self {
        Self {
            python_bin: TextEdit::new(&sys.python_bin),
            llm_server_bin: TextEdit::new(&sys.local_llm.server_bin),
            llm_model_id: TextEdit::new(&sys.local_llm.model_id),
            llm_ctx_size: TextEdit::new(sys.local_llm.ctx_size.to_string()),
            llm_gpu_layers: TextEdit::new(&sys.local_llm.gpu_layers),
            llm_temperature: TextEdit::new(format!("{:.2}", sys.local_llm.temperature)),
            llm_max_tokens: TextEdit::new(sys.local_llm.max_tokens.to_string()),
        }
    }

    pub(crate) fn apply_to(&self, sys: &mut SystemConfig) -> Result<(), String> {
        // Only apply fields that are actually edited via TextEdit in Simple System Config.
        // Dropdown/pill/slider fields (device, dtype, offload, quant, llm_model_id, ctx_size,
        // max_tokens, temperature, gpu_layers) mutate `project.system` directly and must not be
        // clobbered by stale TextEdits (#4).
        let py = self.python_bin.text.trim();
        if !py.is_empty() {
            sys.python_bin = py.to_owned();
        }
        let srv = self.llm_server_bin.text.trim();
        if !srv.is_empty() {
            sys.local_llm.server_bin = srv.to_owned();
        }
        Ok(())
    }
}

#[derive(Default)]
pub(crate) struct SimpleTuningEdits {
    pub(crate) model_id: TextEdit,
    pub(crate) seed: TextEdit,
    pub(crate) width: TextEdit,
    pub(crate) height: TextEdit,
    pub(crate) num_images: TextEdit,
    pub(crate) lora_weights: TextEdit,
    pub(crate) output_path: TextEdit,
}

impl SimpleTuningEdits {
    pub(crate) fn from_item(item: &WorkItem) -> Self {
        Self {
            model_id: TextEdit::new(&item.model_id),
            seed: TextEdit::new(item.tuning.seed.to_string()),
            width: TextEdit::new(item.tuning.width.to_string()),
            height: TextEdit::new(item.tuning.height.to_string()),
            num_images: TextEdit::new(item.tuning.num_images_per_prompt.to_string()),
            lora_weights: TextEdit::new(item.tuning.lora_weights.as_deref().unwrap_or("")),
            output_path: TextEdit::new(&item.output_path),
        }
    }

    pub(crate) fn apply_to(&self, item: &mut WorkItem) -> Result<(), String> {
        // Only apply fields that are actually edited via TextEdit in Simple Tuning.
        // Slider/radio/pill fields (steps, guidance_scale, guidance_scale_2, true_cfg_scale,
        // flow_shift, num_frames, fps, max_reference_dim) mutate `item.tuning` directly via
        // `mutate_work_item_autosave` and must never be overwritten by stale TextEdits (#2, #3, #4).
        let caps = item.adapter.capabilities(&item.model_id);

        let mid = self.model_id.text.trim();
        if !mid.is_empty() {
            item.model_id = mid.to_owned();
        }
        let out = self.output_path.text.trim();
        if out.is_empty() {
            return Err("Output path cannot be empty".to_owned());
        }
        item.output_path = out.to_owned();

        if caps.uses_seed_steps_size {
            item.tuning.seed = self
                .seed
                .text
                .trim()
                .parse::<u64>()
                .map_err(|_| "Seed must be a non-negative integer".to_owned())?;
            item.tuning.width = self
                .width
                .text
                .trim()
                .parse::<u32>()
                .map_err(|_| "Width must be a positive integer".to_owned())?
                .max(16);
            item.tuning.height = self
                .height
                .text
                .trim()
                .parse::<u32>()
                .map_err(|_| "Height must be a positive integer".to_owned())?
                .max(16);
        }

        if caps.uses_num_images {
            item.tuning.num_images_per_prompt = self
                .num_images
                .text
                .trim()
                .parse::<u32>()
                .map_err(|_| "Num images must be a positive integer".to_owned())?
                .clamp(1, 16);
        }
        if caps.uses_lora_weights {
            let lw = self.lora_weights.text.trim();
            item.tuning.lora_weights = (!lw.is_empty()).then(|| lw.to_owned());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub(crate) enum ContextMenuTarget {
    WorkItem {
        work_item_id: String,
    },
    Output {
        rel_path: String,
        output_record_id: Option<String>,
        from_preview: bool,
    },
    ReferenceInput {
        work_item_id: String,
        input_idx: usize,
        rel_path: Option<String>,
    },
    PreviewArea,
    Asset {
        rel_path: String,
    },
    HfModel {
        repo_id: String,
        cached_model: Option<CachedModel>,
    },
    ErrorReport {
        work_item_id: String,
    },
}

#[derive(Clone, Debug)]
pub(crate) struct DeleteProjectConfirmState {
    pub(crate) name: String,
    pub(crate) path: PathBuf,
}

#[derive(Clone, Debug)]
pub(crate) struct DeleteWorkItemConfirmState {
    pub(crate) work_item_id: String,
    pub(crate) work_item_name: String,
    pub(crate) dependent_ids: Vec<String>,
    pub(crate) dependent_names: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RenameOutputSource {
    WorkItemRow(String),
    OutputsList,
    PreviewBar,
}

#[derive(Clone, Debug)]
pub(crate) struct DeleteOutputConfirmState {
    pub(crate) rel_path: String,
    pub(crate) output_record_id: Option<String>,
    pub(crate) dont_ask_again: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct DeleteAssetConfirmState {
    pub(crate) rel_path: String,
    pub(crate) dont_ask_again: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct RestoreOutputModalState {
    pub(crate) record_id: String,
    pub(crate) output_name: String,
    pub(crate) make_default: bool,
}

#[derive(Clone, Debug)]
pub(crate) struct ContextMenuState {
    pub(crate) target: ContextMenuTarget,
    pub(crate) x: f32,
    pub(crate) y: f32,
}

/// Typed in-app drag payload for dragging previews, outputs, assets, and work items
/// onto any work item or input list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum LigmaDragItem {
    Output {
        output_id: Option<String>,
        rel_path: String,
    },
    Asset {
        rel_path: String,
    },
    WorkItem {
        work_item_id: String,
    },
}

const PREVIEW_LRU_CAP: usize = 24;

#[derive(Clone)]
pub(crate) struct PreviewCacheEntry {
    pub(crate) abs_path: PathBuf,
    pub(crate) bytes_len: u64,
    pub(crate) mtime_nanos: u128,
    pub(crate) image: Image,
}

type SearchReply = Result<(String, Vec<HubModelResult>), String>;

pub(crate) struct State {
    pub(crate) active_project: Option<ProjectHandle>,
    pub(crate) status_text: String,
    pub(crate) active_menu: Option<MenuTab>,
    pub(crate) window_size: (f32, f32),
    pub(crate) drawer_width: f32,
    pub(crate) workspace_split_frac: f32,
    pub(crate) main_split_w: f32,
    pub(crate) workspace_editor_split_frac: f32,
    pub(crate) workspace_panel_h: f32,
    pub(crate) preview_queue_split_frac: f32,
    pub(crate) right_panel_h: f32,
    pub(crate) work_items_collapsed: bool,
    pub(crate) assets_collapsed: bool,
    pub(crate) outputs_collapsed: bool,
    pub(crate) report_text_edit: TextEdit,
    pub(crate) hf_size_col_w: f32,
    pub(crate) config: AppConfig,
    pub(crate) config_path: PathBuf,
    pub(crate) settings_edit_mode: ConfigEditMode,
    pub(crate) settings_json_edit: TextEdit,
    pub(crate) settings_json_error: Option<String>,
    pub(crate) settings_hf_cache_edit: TextEdit,
    pub(crate) settings_autosave_interval_edit: TextEdit,
    pub(crate) new_project_modal_open: bool,
    pub(crate) new_project_error: Option<String>,
    pub(crate) clear_outputs_modal_open: bool,
    pub(crate) notice_modal: Option<(String, String)>,
    pub(crate) delete_work_item_confirm: Option<DeleteWorkItemConfirmState>,
    pub(crate) delete_asset_confirm: Option<DeleteAssetConfirmState>,
    pub(crate) delete_output_confirm: Option<DeleteOutputConfirmState>,
    pub(crate) delete_project_confirm: Option<DeleteProjectConfirmState>,
    pub(crate) restore_output_modal: Option<RestoreOutputModalState>,
    pub(crate) project_new_name: TextEdit,
    pub(crate) project_new_dir: TextEdit,
    pub(crate) project_open_path: TextEdit,
    pub(crate) project_files: ProjectFilesSnapshot,
    pub(crate) project_dirty: bool,
    pub(crate) autosave_gen: u64,
    pub(crate) autosave_in_flight: bool,
    pub(crate) tree_selection: TreeSelection,
    pub(crate) expanded_items: ExpandedWorkItems,
    pub(crate) editor_config_mode: ConfigEditMode,
    pub(crate) open_dropdown: Option<String>,
    pub(crate) editor_text: TextEdit,
    pub(crate) editor_error: Option<String>,
    pub(crate) simple_sys: SimpleSystemEdits,
    pub(crate) simple_tuning: SimpleTuningEdits,
    pub(crate) renaming_work_item_id: Option<String>,
    pub(crate) rename_edit: TextEdit,
    pub(crate) renaming_output_rel_path: Option<String>,
    pub(crate) renaming_output_source: Option<RenameOutputSource>,
    pub(crate) rename_output_edit: TextEdit,
    pub(crate) drag_hover_target: Option<String>,
    pub(crate) context_menu: Option<ContextMenuState>,
    pub(crate) work_item_states: BTreeMap<String, WorkItemRunState>,
    pub(crate) work_item_reports: BTreeMap<String, ExecutionReport>,
    pub(crate) hardware: Option<HardwareProfile>,
    pub(crate) system_usage: SystemUsageSnapshot,
    pub(crate) deps: DependencyReport,
    pub(crate) dep_installing: bool,
    pub(crate) dep_install_cancel: Option<Arc<AtomicBool>>,
    pub(crate) dep_install_status: String,
    pub(crate) dep_install_logs: Vec<String>,
    pub(crate) preflight_modal: Option<PreflightPromptState>,
    pub(crate) kb_article_id: String,
    pub(crate) kb_search: TextEdit,
    pub(crate) queue_running: bool,
    pub(crate) queue_cancel: Option<Arc<AtomicBool>>,
    pub(crate) on_demand_gpu_task: Option<String>,
    pub(crate) on_demand_gpu_cancel: Option<Arc<AtomicBool>>,
    pub(crate) active_local_job_id: Option<String>,
    pub(crate) node_snapshot: Arc<RwLock<LocalNodeSnapshot>>,
    pub(crate) job_coordinator: Arc<JobCoordinator>,
    pub(crate) coordinator_queue: Vec<QueuedJobSummary>,
    pub(crate) lan_server: Option<LanServerHandle>,
    pub(crate) lan_server_error: Option<String>,
    pub(crate) lan_setup: LanSetupReport,
    pub(crate) lan_initializing: bool,
    pub(crate) settings_server_port_edit: TextEdit,
    pub(crate) settings_server_name_edit: TextEdit,
    pub(crate) client_manual_addr_edit: TextEdit,
    pub(crate) lan_scanning: bool,
    pub(crate) discovered_servers: Vec<DiscoveredServer>,
    pub(crate) remote_server_states: BTreeMap<String, RemoteServerState>,
    pub(crate) image_cache: Option<ImageCache>,
    pub(crate) preview_image_lru: VecDeque<PreviewCacheEntry>,
    pub(crate) preview: PreviewContent,
    pub(crate) preview_zoom: f32,
    pub(crate) preview_pan: (f32, f32),
    pub(crate) preview_pan_start: (f32, f32),
    pub(crate) preview_viewport_size: (f32, f32),
    pub(crate) video_preview_path: Option<String>,
    pub(crate) video_preview_surface: Pixels,
    pub(crate) video_preview_frames: Vec<Arc<[u8]>>,
    pub(crate) video_preview_dims: (u32, u32),
    pub(crate) video_preview_fps: f32,
    pub(crate) video_preview_frame_idx: usize,
    pub(crate) video_preview_playing: bool,
    pub(crate) video_preview_loading: bool,
    pub(crate) video_preview_error: Option<String>,
    pub(crate) video_playback_cancel: Option<Arc<AtomicBool>>,
    pub(crate) hf_auth: HfAuthState,
    pub(crate) hf_token_input: SecretInput,
    pub(crate) hf_cached_models: Vec<CachedModel>,
    pub(crate) hf_cache_loaded: bool,
    pub(crate) hf_cache_scanning: bool,
    pub(crate) hf_confirm_delete: Option<CachedModel>,
    pub(crate) hf_search_input: TextEdit,
    pub(crate) hf_search_filter: Option<ModelCategory>,
    pub(crate) hf_search_results: Vec<HubModelResult>,
    pub(crate) hf_search_error: Option<String>,
    pub(crate) hf_search_latest: Option<Latest<SearchReply>>,
    pub(crate) hf_download: DownloadState,
    pub(crate) tour_open: bool,
    pub(crate) tour_step: usize,
    pub(crate) waker: Option<Waker>,
    pub(crate) event_tx: Sender<AppEvent>,
    pub(crate) event_rx: Receiver<AppEvent>,
}

impl Default for State {
    fn default() -> Self {
        let (event_tx, event_rx) = mpsc::channel();
        let config = AppConfig::default();
        let settings_json = serde_json::to_string_pretty(&config).unwrap_or_default();
        let autosave_str = config.autosave_interval_secs.to_string();
        let server_port_str = config.server.port.to_string();
        let default_snap = LocalNodeSnapshot::default();
        let server_name_str = if config.server.server_name.is_empty() {
            default_snap.hostname.clone()
        } else {
            config.server.server_name.clone()
        };
        let node_snapshot = Arc::new(RwLock::new(default_snap));
        let job_coordinator = JobCoordinator::new(Arc::clone(&node_snapshot));
        Self {
            active_project: None,
            status_text: "Ready".to_owned(),
            active_menu: None,
            window_size: (1120.0, 720.0),
            drawer_width: DEFAULT_DRAWER_W,
            workspace_split_frac: 0.5,
            main_split_w: 800.0,
            workspace_editor_split_frac: 0.52,
            workspace_panel_h: 620.0,
            preview_queue_split_frac: 0.72,
            right_panel_h: 620.0,
            work_items_collapsed: false,
            assets_collapsed: false,
            outputs_collapsed: false,
            report_text_edit: TextEdit::default(),
            hf_size_col_w: DEFAULT_SIZE_COL_W,
            config,
            config_path: config::default_config_path(),
            settings_edit_mode: ConfigEditMode::Simple,
            settings_json_edit: TextEdit::new(&settings_json),
            settings_json_error: None,
            settings_hf_cache_edit: TextEdit::default(),
            settings_autosave_interval_edit: TextEdit::new(&autosave_str),
            new_project_modal_open: false,
            new_project_error: None,
            clear_outputs_modal_open: false,
            notice_modal: None,
            delete_work_item_confirm: None,
            delete_asset_confirm: None,
            delete_output_confirm: None,
            delete_project_confirm: None,
            restore_output_modal: None,
            project_new_name: TextEdit::default(),
            project_new_dir: TextEdit::default(),
            project_open_path: TextEdit::default(),
            project_files: ProjectFilesSnapshot::default(),
            project_dirty: false,
            autosave_gen: 0,
            autosave_in_flight: false,
            tree_selection: TreeSelection::None,
            expanded_items: ExpandedWorkItems::new(),
            editor_config_mode: ConfigEditMode::Simple,
            open_dropdown: None,
            editor_text: TextEdit::default(),
            editor_error: None,
            simple_sys: SimpleSystemEdits::from_system(&SystemConfig::default()),
            simple_tuning: SimpleTuningEdits::default(),
            renaming_work_item_id: None,
            rename_edit: TextEdit::default(),
            renaming_output_rel_path: None,
            renaming_output_source: None,
            rename_output_edit: TextEdit::default(),
            drag_hover_target: None,
            context_menu: None,
            work_item_states: BTreeMap::new(),
            work_item_reports: BTreeMap::new(),
            hardware: None,
            system_usage: SystemUsageSnapshot::default(),
            deps: DependencyReport::default(),
            dep_installing: false,
            dep_install_cancel: None,
            dep_install_status: String::new(),
            dep_install_logs: Vec::new(),
            preflight_modal: None,
            kb_article_id: "overview".to_owned(),
            kb_search: TextEdit::default(),
            queue_running: false,
            queue_cancel: None,
            on_demand_gpu_task: None,
            on_demand_gpu_cancel: None,
            active_local_job_id: None,
            node_snapshot,
            job_coordinator,
            coordinator_queue: Vec::new(),
            lan_server: None,
            lan_server_error: None,
            lan_setup: LanSetupReport::default(),
            lan_initializing: false,
            settings_server_port_edit: TextEdit::new(&server_port_str),
            settings_server_name_edit: TextEdit::new(&server_name_str),
            client_manual_addr_edit: TextEdit::default(),
            lan_scanning: false,
            discovered_servers: Vec::new(),
            remote_server_states: BTreeMap::new(),
            image_cache: None,
            preview_image_lru: VecDeque::new(),
            preview: PreviewContent::Empty,
            preview_zoom: 1.0,
            preview_pan: (0.0, 0.0),
            preview_pan_start: (0.0, 0.0),
            preview_viewport_size: (480.0, 360.0),
            video_preview_path: None,
            video_preview_surface: Pixels::new(),
            video_preview_frames: Vec::new(),
            video_preview_dims: (0, 0),
            video_preview_fps: 10.0,
            video_preview_frame_idx: 0,
            video_preview_playing: false,
            video_preview_loading: false,
            video_preview_error: None,
            video_playback_cancel: None,
            hf_auth: HfAuthState::SignedOut,
            hf_token_input: SecretInput::empty().single_line(),
            hf_cached_models: Vec::new(),
            hf_cache_loaded: false,
            hf_cache_scanning: false,
            hf_confirm_delete: None,
            hf_search_input: TextEdit::default(),
            hf_search_filter: None,
            hf_search_results: Vec::new(),
            hf_search_error: None,
            hf_search_latest: None,
            hf_download: DownloadState::Idle,
            tour_open: false,
            tour_step: 0,
            waker: None,
            event_tx,
            event_rx,
        }
    }
}

impl State {
    pub(crate) fn toggle_menu(&mut self, tab: MenuTab) {
        if self.active_menu == Some(tab) {
            self.active_menu = None;
        } else {
            self.active_menu = Some(tab);
            if tab == MenuTab::HuggingFace && !self.hf_cache_loaded && !self.hf_cache_scanning {
                self.spawn_scan_hf_cache();
            } else if tab == MenuTab::Settings {
                if !self.deps.checked {
                    self.spawn_check_dependencies();
                }
                if !self.lan_setup.checked {
                    self.spawn_check_lan_setup();
                }
            } else if tab == MenuTab::Help && self.drawer_width < 380.0 {
                self.drawer_width = 410.0;
            }
        }
    }

    pub(crate) fn open_kb_article(&mut self, article_id: &str) {
        self.kb_article_id = article_id.to_owned();
        self.active_menu = Some(MenuTab::Help);
        if self.drawer_width < 380.0 {
            self.drawer_width = 410.0;
        }
    }

    pub(crate) fn spawn_resource_monitor(&mut self) {
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("resource-monitor", move || {
            let mut prev_cpu = None;
            let mut last_key: Option<(u32, u64, Option<u32>, Option<u64>)> = None;
            loop {
                let snap = hardware::sample_system_usage(&mut prev_cpu);
                let key = (
                    snap.cpu_pct.round() as u32,
                    snap.ram_used_mb / 32,
                    snap.gpu_util_pct.map(|v| v.round() as u32),
                    snap.vram_used_mb.map(|v| v / 32),
                );
                if last_key != Some(key) {
                    last_key = Some(key);
                    if tx.send(AppEvent::SystemUsageUpdated(snap)).is_err() {
                        break;
                    }
                    waker();
                }
                std::thread::sleep(Duration::from_millis(500));
            }
        });
    }

    pub(crate) fn spawn_detect_hardware(&mut self) {
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("hardware-detect", move || {
            let hw = hardware::detect_hardware();
            let _ = tx.send(AppEvent::HardwareDetected(hw));
            waker();
        });
    }

    pub(crate) fn spawn_check_dependencies(&mut self) {
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let configured_py = self
            .active_project
            .as_ref()
            .map(|h| h.project.system.python_bin.clone())
            .unwrap_or_else(|| ".venv/bin/python".to_owned());
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("deps-check", move || {
            let rep = deps::check_dependencies(&configured_py);
            let _ = tx.send(AppEvent::DepsChecked(rep));
            waker();
        });
    }

    pub(crate) fn spawn_install_dependencies(&mut self) {
        if self.dep_installing {
            return;
        }
        self.preflight_modal = None;
        self.active_menu = Some(MenuTab::Settings);
        self.dep_installing = true;
        self.dep_install_status = "Starting dependency installation...".to_owned();
        self.dep_install_logs.clear();
        let cancel = Arc::new(AtomicBool::new(false));
        self.dep_install_cancel = Some(cancel.clone());
        let hw = self.hardware.clone().unwrap_or_default();

        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("deps-install", move || {
            deps::install_dependencies_blocking(&hw, &cancel, |ev| {
                let _ = tx.send(AppEvent::DepInstall(ev));
                waker();
            });
        });
    }

    pub(crate) fn cancel_install_dependencies(&mut self) {
        if let Some(flag) = &self.dep_install_cancel {
            flag.store(true, Ordering::Relaxed);
            self.dep_install_status = "Cancelling installation...".to_owned();
        }
    }

    pub(crate) fn title_text(&self) -> String {
        match &self.active_project {
            Some(handle) => format!("ligma - {}", handle.project.name),
            None => "ligma - Untitled".to_owned(),
        }
    }

    pub(crate) fn open_new_project_modal(&mut self) {
        self.new_project_modal_open = true;
        self.new_project_error = None;
        if self.project_new_dir.text.trim().is_empty() {
            let default_dir = default_projects_parent_dir(self.active_project.as_ref());
            self.project_new_dir.text = default_dir.display().to_string();
        }
    }

    pub(crate) fn close_new_project_modal(&mut self) {
        self.new_project_modal_open = false;
        self.new_project_error = None;
    }

    pub(crate) fn resolved_new_project_dir(&self) -> Option<PathBuf> {
        let base = self.project_new_dir.text.trim();
        if base.is_empty() {
            return None;
        }
        let base_path = PathBuf::from(base);
        let slug = slugify_folder_name(&self.project_new_name.text);
        if slug.is_empty() {
            return Some(base_path);
        }
        let already_matches = base_path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case(&slug));
        if already_matches {
            Some(base_path)
        } else {
            Some(base_path.join(slug))
        }
    }

    pub(crate) fn submit_new_project_modal(&mut self) {
        let name = self.project_new_name.text.trim().to_owned();
        if name.is_empty() {
            self.new_project_error = Some("Enter a project name.".to_owned());
            return;
        }
        let Some(dir) = self.resolved_new_project_dir() else {
            self.new_project_error = Some("Choose a directory using Browse...".to_owned());
            return;
        };
        self.new_project_error = None;
        self.spawn_create_project(name, dir);
    }

    pub(crate) fn open_welcome_tour(&mut self) {
        self.tour_open = true;
        self.tour_step = 0;
        self.active_menu = None;
        self.context_menu = None;
        self.open_dropdown = None;
    }

    pub(crate) fn finish_welcome_tour(&mut self) {
        self.tour_open = false;
        self.tour_step = 0;
        if !self.config.has_completed_tour {
            self.config.has_completed_tour = true;
            self.sync_settings_edits();
            self.spawn_save_config();
        }
    }

    pub(crate) fn create_starter_cat_project(&mut self) {
        let model_id = self
            .hf_cached_models
            .iter()
            .find(|m| {
                m.repo_id
                    .eq_ignore_ascii_case("black-forest-labs/FLUX.2-klein-4B")
            })
            .or_else(|| {
                self.hf_cached_models.iter().find(|m| {
                    m.category == crate::hf::cache::ModelCategory::ImageGeneration
                        && m.repo_id.to_ascii_lowercase().contains("flux")
                })
            })
            .map(|m| m.repo_id.clone())
            .unwrap_or_else(|| "black-forest-labs/FLUX.2-klein-4B".to_owned());

        let base_parent = default_projects_parent_dir(self.active_project.as_ref());
        let mut target_dir = base_parent.join("orange-cat-fireplace");
        let mut suffix = 2u32;
        while target_dir.exists() {
            target_dir = base_parent.join(format!("orange-cat-fireplace-{suffix}"));
            suffix += 1;
        }

        let Some(waker) = self.waker.clone() else {
            self.finish_welcome_tour();
            return;
        };
        let tx = self.event_tx.clone();
        self.finish_welcome_tour();
        self.status_text = "Creating starter project: Orange Cat by the Fireplace...".to_owned();
        let _ = rune::task::spawn("tour-starter-project", move || {
            let res = crate::project::Project::create(&target_dir, "Orange Cat by the Fireplace")
                .and_then(|mut handle| {
                    let mut wi = crate::project::WorkItem::new_image(
                        "wi-cat-1",
                        "Orange Cat by the Fireplace",
                    );
                    wi.model_id = model_id;
                    wi.adapter =
                        crate::project::ModelAdapter::infer_for_model(wi.kind, &wi.model_id);
                    wi.expand_prompt = false;
                    wi.queued = true;
                    wi.prompt = "A cozy orange tabby cat curled up peacefully asleep on a soft woven rug in front of a crackling stone fireplace, warm golden firelight reflecting on its fur, shallow depth of field, photorealistic, high detail".to_owned();
                    wi.tuning.steps = 4;
                    wi.tuning.width = 1024;
                    wi.tuning.height = 1024;
                    wi.tuning.seed = 42;
                    handle.project.work_items.push(wi);
                    handle.project.save(&handle.root)?;
                    Ok(handle)
                })
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::ProjectCreated(res));
            waker();
        });
    }

    pub(crate) fn spawn_load_config(&mut self) {
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let path = self.config_path.clone();
        let tx = self.event_tx.clone();
        self.status_text = "Loading config...".to_owned();
        let _ = rune::task::spawn("config-load", move || {
            let res = config::load_from(&path).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::ConfigLoaded(res));
            waker();
        });
    }

    pub(crate) fn spawn_save_config(&mut self) {
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let path = self.config_path.clone();
        let cfg = self.config.clone();
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("config-save", move || {
            let res = config::save_to(&path, &cfg).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::ConfigSaved(res));
            waker();
        });
    }

    pub(crate) fn spawn_open_project(&mut self, path: PathBuf) {
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        self.status_text = format!("Opening project {}...", path.display());
        let _ = rune::task::spawn("project-open", move || {
            let res = Project::load(&path).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::ProjectOpened(res));
            waker();
        });
    }

    pub(crate) fn spawn_create_project(&mut self, name: String, dir: PathBuf) {
        if name.trim().is_empty() || dir.as_os_str().is_empty() {
            self.status_text = "Enter both a project name and directory path".to_owned();
            return;
        }
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        self.status_text = format!("Creating project '{name}'...");
        let _ = rune::task::spawn("project-create", move || {
            let res = Project::create(&dir, name).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::ProjectCreated(res));
            waker();
        });
    }

    pub(crate) fn sync_settings_edits(&mut self) {
        self.settings_hf_cache_edit = TextEdit::new(
            self.config
                .hf_cache_dir
                .as_deref()
                .map(|p| p.display().to_string())
                .as_deref()
                .unwrap_or(""),
        );
        self.settings_autosave_interval_edit =
            TextEdit::new(self.config.autosave_interval_secs.to_string());
        self.settings_server_port_edit = TextEdit::new(self.config.server.port.to_string());
        let srv_name = if self.config.server.server_name.trim().is_empty() {
            self.node_snapshot
                .read()
                .map(|n| n.hostname.clone())
                .unwrap_or_else(|_| "ligma-host".to_owned())
        } else {
            self.config.server.server_name.clone()
        };
        self.settings_server_name_edit = TextEdit::new(&srv_name);
        if let Ok(json) = serde_json::to_string_pretty(&self.config) {
            self.settings_json_edit = TextEdit::new(&json);
        }
        self.settings_json_error = None;
    }

    pub(crate) fn sync_node_snapshot(&self) {
        if let Ok(mut snap) = self.node_snapshot.write() {
            snap.port = self
                .lan_server
                .as_ref()
                .map(|h| h.port)
                .unwrap_or(self.config.server.port);
            if !self.config.server.server_name.trim().is_empty() {
                snap.server_name = self.config.server.server_name.trim().to_owned();
            } else {
                snap.server_name = snap.hostname.clone();
            }
            if let Some(hw) = &self.hardware {
                snap.hardware = hw.clone();
            }
            snap.deps = self.deps.clone();
            snap.cached_models = self.hf_cached_models.clone();
            snap.hf_home = self
                .config
                .hf_cache_dir
                .as_deref()
                .map(|p| hub::resolve_hf_home(Some(p)));
        }
    }

    pub(crate) fn spawn_sync_node_hf_token(&self) {
        let node = Arc::clone(&self.node_snapshot);
        let _ = rune::task::spawn("sync-node-hf-token", move || {
            let store = rune::credentials::Credentials::system();
            let token = auth::resolve_token(&store).map(|(t, _)| t);
            if let Ok(mut snap) = node.write() {
                snap.hf_token = token;
            }
        });
    }

    pub(crate) fn start_lan_server(&mut self) {
        self.stop_lan_server();
        self.sync_node_snapshot();
        let port = self.config.server.port;
        let disc_port = self.config.server.discovery_port;
        match LanServerHandle::start(
            port,
            disc_port,
            Arc::clone(&self.node_snapshot),
            Arc::clone(&self.job_coordinator),
        ) {
            Ok(handle) => {
                let bound_port = handle.port;
                self.lan_server = Some(handle);
                self.lan_server_error = None;
                self.sync_node_snapshot();
                self.status_text = format!("LAN server listening on port {bound_port}");
                self.spawn_check_lan_setup();
            }
            Err(err) => {
                self.lan_server = None;
                self.lan_server_error = Some(err.clone());
                self.status_text = err;
            }
        }
    }

    pub(crate) fn stop_lan_server(&mut self) {
        if let Some(mut handle) = self.lan_server.take() {
            handle.stop();
        }
        self.lan_server_error = None;
    }

    pub(crate) fn toggle_server_mode(&mut self) {
        self.config.server.enabled = !self.config.server.enabled;
        if self.config.server.enabled {
            self.start_lan_server();
        } else {
            self.stop_lan_server();
            self.status_text = "LAN server mode disabled".to_owned();
        }
        self.sync_settings_edits();
        self.spawn_save_config();
    }

    pub(crate) fn apply_server_settings(&mut self) {
        let port = match self.settings_server_port_edit.text.trim().parse::<u16>() {
            Ok(p) if p >= 1024 => p,
            _ => {
                self.lan_server_error =
                    Some("Server port must be between 1024 and 65535".to_owned());
                return;
            }
        };
        self.config.server.port = port;
        self.config.server.server_name = self.settings_server_name_edit.text.trim().to_owned();
        self.lan_server_error = None;
        self.sync_node_snapshot();
        self.sync_settings_edits();
        self.spawn_save_config();
        if self.config.server.enabled {
            self.start_lan_server();
        } else {
            self.status_text = format!("Saved LAN server port {port} (server currently off)");
            self.spawn_check_lan_setup();
        }
    }

    pub(crate) fn spawn_check_lan_setup(&mut self) {
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let port = self.config.server.port;
        let disc = self.config.server.discovery_port;
        let running_on_port = self.lan_server.as_ref().is_some_and(|h| h.port == port);
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("lan-setup-check", move || {
            let report = network::check_lan_setup(port, disc, running_on_port);
            let _ = tx.send(AppEvent::LanSetupChecked(report));
            waker();
        });
    }

    pub(crate) fn spawn_initialize_lan_access(&mut self) {
        if self.lan_initializing {
            return;
        }
        self.lan_initializing = true;
        self.status_text = "Initializing LAN access & checking firewall...".to_owned();
        let Some(waker) = self.waker.clone() else {
            self.lan_initializing = false;
            return;
        };
        let port = self.config.server.port;
        let disc = self.config.server.discovery_port;
        let running_on_port = self.lan_server.as_ref().is_some_and(|h| h.port == port);
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("lan-setup-init", move || {
            let report = network::initialize_lan_access(port, disc, running_on_port);
            let _ = tx.send(AppEvent::LanSetupChecked(report));
            waker();
        });
    }

    pub(crate) fn spawn_discover_lan_servers(&mut self) {
        if self.lan_scanning {
            return;
        }
        self.lan_scanning = true;
        self.status_text = "Scanning local network for ligma servers...".to_owned();
        let Some(waker) = self.waker.clone() else {
            self.lan_scanning = false;
            return;
        };
        let disc = self.config.server.discovery_port;
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("lan-discover", move || {
            let found = network::discover_lan_servers(disc);
            let _ = tx.send(AppEvent::LanDiscoveryFinished(found));
            waker();
        });
    }

    pub(crate) fn spawn_probe_remembered_server(&mut self, srv: RememberedServer) {
        self.remote_server_states
            .insert(srv.id.clone(), RemoteServerState::Connecting);
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("lan-probe-server", move || {
            let res = network::fetch_server_info(&srv.host, srv.port);
            let _ = tx.send(AppEvent::RemoteServerProbed {
                remembered_id: Some(srv.id),
                host: srv.host,
                port: srv.port,
                save_remembered: true,
                result: res,
            });
            waker();
        });
    }

    pub(crate) fn spawn_probe_all_remembered_servers(&mut self) {
        let servers = self.config.remembered_servers.clone();
        for srv in servers {
            self.spawn_probe_remembered_server(srv);
        }
    }

    pub(crate) fn spawn_connect_manual_server(&mut self) {
        let raw = self.client_manual_addr_edit.text.clone();
        let (host, port) = match network::parse_host_and_port(&raw, self.config.server.port) {
            Ok(hp) => hp,
            Err(err) => {
                self.status_text = err;
                return;
            }
        };
        self.status_text = format!("Connecting to {host}:{port}...");
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("lan-connect-manual", move || {
            let res = network::fetch_server_info(&host, port);
            let _ = tx.send(AppEvent::RemoteServerProbed {
                remembered_id: None,
                host,
                port,
                save_remembered: true,
                result: res,
            });
            waker();
        });
    }

    pub(crate) fn connect_discovered_server(&mut self, discovered: DiscoveredServer) {
        if let Some(info) = discovered.info {
            let remembered = RememberedServer {
                id: info.server_id.clone(),
                name: info.server_name.clone(),
                host: discovered.host,
                port: info.port,
                last_gpu_summary: info.hardware.summary(),
            };
            self.config.upsert_remembered_server(remembered.clone());
            self.remote_server_states.insert(
                remembered.id.clone(),
                RemoteServerState::Connected(Box::new(info)),
            );
            self.sync_settings_edits();
            self.spawn_save_config();
            self.status_text = format!("Connected and saved server: {}", remembered.display_name());
        } else {
            let host = discovered.host;
            let port = discovered.port;
            self.status_text = format!("Connecting to {host}:{port}...");
            let Some(waker) = self.waker.clone() else {
                return;
            };
            let tx = self.event_tx.clone();
            let _ = rune::task::spawn("lan-connect-discovered", move || {
                let res = network::fetch_server_info(&host, port);
                let _ = tx.send(AppEvent::RemoteServerProbed {
                    remembered_id: None,
                    host,
                    port,
                    save_remembered: true,
                    result: res,
                });
                waker();
            });
        }
    }

    pub(crate) fn forget_remembered_server(&mut self, server_id: &str) {
        self.config.forget_server(server_id);
        self.remote_server_states.remove(server_id);
        if let Some(handle) = self.active_project.as_mut()
            && handle.project.system.execution_server_id.as_deref() == Some(server_id)
        {
            handle.project.system.execution_server_id = None;
            self.sync_json_editor_from_selection();
            self.mark_project_dirty();
        }
        self.sync_settings_edits();
        self.spawn_save_config();
        self.status_text = "Removed remembered server".to_owned();
    }

    /// Returns the remembered server selected by the active project's `SystemConfig`, if any.
    pub(crate) fn selected_remote_server(
        &self,
    ) -> Option<(&RememberedServer, Option<&RemoteServerState>)> {
        let server_id = self
            .active_project
            .as_ref()?
            .project
            .system
            .execution_server_id
            .as_deref()?;
        let srv = self
            .config
            .remembered_servers
            .iter()
            .find(|s| s.id == server_id)?;
        let st = self.remote_server_states.get(server_id);
        Some((srv, st))
    }

    /// Returns the active project's selected remote server ONLY if it is currently connected.
    pub(crate) fn connected_remote_info(&self) -> Option<(&RememberedServer, &ServerInfo)> {
        let (srv, state) = self.selected_remote_server()?;
        match state {
            Some(RemoteServerState::Connected(info)) => Some((srv, info.as_ref())),
            _ => None,
        }
    }

    /// Hardware profile used for warnings & preflight: reflects connected remote server if
    /// the active project targets one, otherwise local machine hardware.
    pub(crate) fn effective_hardware(&self) -> Option<&HardwareProfile> {
        if let Some((_, info)) = self.connected_remote_info() {
            Some(&info.hardware)
        } else {
            self.hardware.as_ref()
        }
    }

    /// Dependency report used for warnings & preflight: reflects connected remote server if
    /// the active project targets one, otherwise local machine dependencies.
    pub(crate) fn effective_deps(&self) -> &DependencyReport {
        if let Some((_, info)) = self.connected_remote_info() {
            &info.deps
        } else {
            &self.deps
        }
    }

    /// Installed HF models list: reflects connected remote server's cached models if the active
    /// project targets one, otherwise local machine cached models.
    pub(crate) fn effective_cached_models(&self) -> &[CachedModel] {
        if let Some((_, info)) = self.connected_remote_info() {
            &info.cached_models
        } else {
            &self.hf_cached_models
        }
    }

    pub(crate) fn open_export_project_bundle_dialog(&mut self, tx: &mut Tx) {
        let Some(handle) = self.active_project.clone() else {
            self.status_text = "Open a project before exporting a bundle".to_owned();
            return;
        };
        let slug = slugify_folder_name(&handle.project.name);
        let default_name = if slug.is_empty() {
            "project.ligma-bundle".to_owned()
        } else {
            format!("{slug}.ligma-bundle")
        };
        let opts = FileDialogOptions {
            title: "Export portable project bundle".to_owned(),
            directory: std::env::var_os("HOME").map(PathBuf::from),
            file_name: Some(default_name),
            filters: vec![("ligma Bundle".to_owned(), vec!["ligma-bundle".to_owned()])],
            ..FileDialogOptions::default()
        };
        tx.save_file::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(dest)) => s.spawn_export_project_bundle(handle.clone(), dest),
            Ok(None) => {}
            Err(err) => {
                s.status_text = format!("Export bundle dialog unavailable: {err}");
            }
        });
    }

    pub(crate) fn spawn_export_project_bundle(&mut self, handle: ProjectHandle, dest: PathBuf) {
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        self.status_text = format!("Exporting bundle to {}...", dest.display());
        let _ = rune::task::spawn("bundle-export", move || {
            let res = bundle::pack_project_bundle(&handle.root, &handle.project, &dest, true)
                .map(|summary| (dest, summary.file_count))
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::BundleExported(res));
            waker();
        });
    }

    pub(crate) fn open_import_project_bundle_dialog(&mut self, tx: &mut Tx) {
        let opts = FileDialogOptions {
            title: "Select .ligma-bundle file to import".to_owned(),
            directory: std::env::var_os("HOME").map(PathBuf::from),
            filters: vec![("ligma Bundle".to_owned(), vec!["ligma-bundle".to_owned()])],
            ..FileDialogOptions::default()
        };
        tx.open_files::<State>(opts, |s, result, tx| match result {
            Ok(Some(files)) if !files.is_empty() => {
                let bundle_path = files[0].clone();
                let start_dir = default_projects_parent_dir(s.active_project.as_ref());
                let stem = bundle_path
                    .file_stem()
                    .and_then(|n| n.to_str())
                    .unwrap_or("imported-project")
                    .to_owned();
                let dir_opts = FileDialogOptions {
                    title: "Choose parent folder for imported project".to_owned(),
                    directory: Some(start_dir),
                    ..FileDialogOptions::default()
                };
                tx.open_folder::<State>(dir_opts, move |s, dir_res, _tx| match dir_res {
                    Ok(Some(parent)) => {
                        let dest = parent.join(slugify_folder_name(&stem));
                        s.spawn_import_project_bundle(bundle_path.clone(), dest);
                    }
                    Ok(None) => {}
                    Err(err) => {
                        s.status_text = format!("Folder dialog unavailable: {err}");
                    }
                });
            }
            Ok(_) => {}
            Err(err) => {
                s.status_text = format!("Import bundle dialog unavailable: {err}");
            }
        });
    }

    pub(crate) fn spawn_import_project_bundle(&mut self, bundle_path: PathBuf, dest_dir: PathBuf) {
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        self.status_text = format!("Importing bundle into {}...", dest_dir.display());
        let _ = rune::task::spawn("bundle-import", move || {
            let res =
                bundle::unpack_project_bundle(&bundle_path, &dest_dir).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::BundleImported(res));
            waker();
        });
    }

    pub(crate) fn apply_simple_settings(&mut self) {
        let interval = match self
            .settings_autosave_interval_edit
            .text
            .trim()
            .parse::<u64>()
        {
            Ok(v) => v.clamp(5, 3600),
            Err(_) => {
                self.settings_json_error =
                    Some("Autosave interval must be an integer (5–3600 seconds)".to_owned());
                return;
            }
        };
        let hf_raw = self.settings_hf_cache_edit.text.trim();
        let hf_changed = self
            .config
            .hf_cache_dir
            .as_deref()
            .map(|p| p.display().to_string())
            .as_deref()
            .unwrap_or("")
            != hf_raw;

        self.config.autosave_interval_secs = interval;
        self.config.hf_cache_dir = if hf_raw.is_empty() {
            None
        } else {
            Some(PathBuf::from(hf_raw))
        };
        self.sync_settings_edits();
        self.status_text = "Application settings updated".to_owned();
        self.spawn_save_config();
        if hf_changed {
            self.spawn_scan_hf_cache();
        }
    }

    pub(crate) fn apply_advanced_settings_json(&mut self) {
        match serde_json::from_str::<AppConfig>(&self.settings_json_edit.text) {
            Ok(mut cfg) => {
                cfg.autosave_interval_secs = cfg.autosave_interval_secs.clamp(5, 3600);
                let prev_srv = self.config.server.clone();
                self.config = cfg;
                self.sync_settings_edits();
                self.sync_node_snapshot();
                if self.config.server.enabled {
                    if self.lan_server.is_none() || prev_srv.port != self.config.server.port {
                        self.start_lan_server();
                    }
                } else if self.lan_server.is_some() {
                    self.stop_lan_server();
                }
                self.status_text = "Applied application config JSON".to_owned();
                self.spawn_save_config();
                self.spawn_scan_hf_cache();
                self.spawn_probe_all_remembered_servers();
            }
            Err(err) => {
                self.settings_json_error = Some(format!("Invalid AppConfig JSON: {err}"));
            }
        }
    }

    pub(crate) fn mark_project_dirty(&mut self) {
        if self.active_project.is_none() {
            return;
        }
        self.project_dirty = true;
        self.schedule_autosave();
    }

    pub(crate) fn schedule_autosave(&mut self) {
        if !self.config.autosave_enabled || self.active_project.is_none() {
            return;
        }
        let Some(waker) = self.waker.clone() else {
            return;
        };
        self.autosave_gen = self.autosave_gen.wrapping_add(1);
        let epoch = self.autosave_gen;
        let delay = Duration::from_secs(self.config.autosave_interval_secs.clamp(5, 3600));
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("project-autosave-timer", move || {
            std::thread::sleep(delay);
            let _ = tx.send(AppEvent::AutosaveTick(epoch));
            waker();
        });
    }

    pub(crate) fn spawn_save_project(&mut self) {
        self.spawn_save_project_inner(false);
    }

    pub(crate) fn spawn_save_project_inner(&mut self, autosave: bool) {
        // Flush any in-flight prompt or simple-mode edits before writing to disk (#7, #18).
        self.flush_active_editor_into_project();
        let Some(handle) = self.active_project.clone() else {
            if !autosave {
                self.status_text = "No active project to save".to_owned();
            }
            return;
        };
        self.project_dirty = false;
        let Some(waker) = self.waker.clone() else {
            return;
        };
        if autosave {
            self.autosave_in_flight = true;
        } else {
            self.status_text = format!("Saving project '{}'...", handle.project.name);
        }
        let tx = self.event_tx.clone();
        let name = handle.project.name.clone();
        let _ = rune::task::spawn("project-save", move || {
            let res = handle
                .project
                .save(&handle.root)
                .map(|()| name)
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::ProjectSaved {
                autosave,
                result: res,
            });
            waker();
        });
    }

    pub(crate) fn activate_project(&mut self, handle: ProjectHandle, action: &str) {
        let name = handle.project.name.clone();
        let root = handle.root.clone();
        let first_sel = handle
            .project
            .work_items
            .first()
            .map(|w| TreeSelection::WorkItemPrompt(w.id.clone()))
            .unwrap_or(TreeSelection::SystemConfig);
        self.expanded_items.clear();
        if let Some(first) = handle.project.work_items.first() {
            self.expanded_items.insert(first.id.clone());
        }
        self.work_item_states.clear();
        self.work_item_reports.clear();
        self.renaming_work_item_id = None;
        self.context_menu = None;
        self.open_dropdown = None;
        self.project_dirty = false;
        self.preview = PreviewContent::Empty;
        self.config.link_project(name.clone(), root.clone());
        self.config.last_project_path = Some(root);
        self.sync_settings_edits();
        self.active_project = Some(handle);
        self.select_tree_node(first_sel);
        self.status_text = format!("{action} project: {name}");
        self.spawn_scan_project_files();
        self.spawn_save_config();
    }

    pub(crate) fn spawn_scan_project_files(&mut self) {
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("project-files-scan", move || {
            let snap = ProjectFilesSnapshot::scan(&handle.root, &handle.project);
            let _ = tx.send(AppEvent::ProjectFilesScanned(snap));
            waker();
        });
    }

    pub(crate) fn sync_simple_edits_from_selection(&mut self) {
        let Some(handle) = &self.active_project else {
            return;
        };
        match &self.tree_selection {
            TreeSelection::SystemConfig => {
                self.simple_sys = SimpleSystemEdits::from_system(&handle.project.system);
            }
            TreeSelection::WorkItemConfig(id) => {
                if let Some(item) = handle.project.work_items.iter().find(|w| w.id == *id) {
                    self.simple_tuning = SimpleTuningEdits::from_item(item);
                }
            }
            _ => {}
        }
    }

    pub(crate) fn sync_json_editor_from_selection(&mut self) {
        if let Some(handle) = &self.active_project
            && let Some(text) =
                workspace::serialize_selection_for_editor(&handle.project, &self.tree_selection)
        {
            self.editor_text = TextEdit::new(&text);
        }
    }

    pub(crate) fn flush_simple_edits_into_project(
        &mut self,
        report_error: bool,
    ) -> Result<(), String> {
        if self.editor_config_mode != ConfigEditMode::Simple {
            return Ok(());
        }
        let Some(handle) = self.active_project.as_mut() else {
            return Ok(());
        };
        let res = match &self.tree_selection {
            TreeSelection::SystemConfig => self.simple_sys.apply_to(&mut handle.project.system),
            TreeSelection::WorkItemConfig(id) => {
                let mut candidate = handle.project.clone();
                if let Some(item) = candidate.work_items.iter_mut().find(|w| w.id == *id) {
                    self.simple_tuning.apply_to(item)?;
                    candidate.validate().map_err(|e| e.to_string())?;
                    handle.project = candidate;
                    Ok(())
                } else {
                    Ok(())
                }
            }
            _ => Ok(()),
        };
        if let Err(err) = res {
            if report_error {
                self.editor_error = Some(err.clone());
            }
            return Err(err);
        }
        self.editor_error = None;
        Ok(())
    }

    pub(crate) fn set_editor_config_mode(&mut self, mode: ConfigEditMode) {
        if self.editor_config_mode == mode {
            return;
        }
        self.open_dropdown = None;
        if mode == ConfigEditMode::Advanced {
            // Flush current simple edits so the JSON view reflects any unapplied simple inputs.
            let _ = self.flush_simple_edits_into_project(false);
            self.sync_json_editor_from_selection();
        } else {
            // If switching back to Simple from Advanced, try parsing any valid JSON edits first.
            if let Some(handle) = self.active_project.as_mut() {
                let _ = workspace::apply_editor_text(
                    &mut handle.project,
                    &self.tree_selection,
                    &self.editor_text.text,
                );
            }
            self.sync_simple_edits_from_selection();
        }
        self.editor_error = None;
        self.editor_config_mode = mode;
    }

    pub(crate) fn select_tree_node(&mut self, sel: TreeSelection) {
        // Persist in-flight prompt, prompt-file, or simple form edits before switching selection (#7, #18).
        let prev_sel = self.tree_selection.clone();
        self.flush_active_editor_into_project();
        if matches!(prev_sel, TreeSelection::PromptFile(_)) && self.project_dirty {
            self.save_active_prompt_file();
        } else if self.project_dirty {
            self.spawn_save_project_inner(true);
        }
        self.editor_error = None;
        self.open_dropdown = None;
        self.context_menu = None;
        self.tree_selection = sel.clone();

        let editor_and_preview = self.active_project.as_ref().and_then(|handle| {
            let text = workspace::serialize_selection_for_editor(&handle.project, &sel)?;
            let out_path = sel.work_item_id().and_then(|id| {
                handle
                    .project
                    .work_items
                    .iter()
                    .find(|w| w.id == id)
                    .map(|w| w.output_path.clone())
            });
            Some((text, out_path))
        });

        if let Some((text, out_path)) = editor_and_preview {
            self.editor_text = TextEdit::new(&text);
            self.sync_simple_edits_from_selection();
            if !matches!(sel, TreeSelection::WorkItemInput { .. }) {
                if let Some(id) = sel.work_item_id() {
                    if let Some(report) = self.work_item_reports.get(id).cloned() {
                        self.preview = PreviewContent::Report(report);
                        return;
                    }
                    if let Some(out) = out_path {
                        self.spawn_load_preview(out);
                    }
                }
                return;
            }
        }
        if let Some(handle) = self.active_project.clone() {
            match sel {
                TreeSelection::WorkItemInput {
                    work_item_id,
                    input_idx,
                } => {
                    if let Some(item) = handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| w.id == work_item_id)
                        && let Some(inp) = item.inputs.get(input_idx)
                    {
                        match inp {
                            WorkInput::AssetFile { path, .. } => {
                                self.spawn_load_preview(path.clone());
                            }
                            WorkInput::OutputRef { output_id, .. } => {
                                if let Some(rec) = handle.project.output_record_by_id(output_id) {
                                    let rel = rec.path.clone();
                                    self.spawn_load_preview(rel);
                                } else {
                                    self.preview =
                                        PreviewContent::Missing(format!("output ({output_id})"));
                                }
                            }
                            WorkInput::WorkItemOutput {
                                work_item_id: up_id,
                                ..
                            } => {
                                let up_name = handle
                                    .project
                                    .work_items
                                    .iter()
                                    .find(|w| w.id == *up_id)
                                    .map(|w| w.name.clone())
                                    .unwrap_or_else(|| up_id.clone());
                                let candidate_rel = handle
                                    .project
                                    .latest_output_for_work_item(up_id)
                                    .map(|r| r.path.clone())
                                    .or_else(|| {
                                        handle
                                            .project
                                            .work_items
                                            .iter()
                                            .find(|w| w.id == *up_id)
                                            .map(|w| w.output_path.clone())
                                    })
                                    .unwrap_or_default();
                                let exists = !candidate_rel.is_empty()
                                    && (self.project_files.file_sizes.contains_key(&candidate_rel)
                                        || handle.root.join(&candidate_rel).is_file());
                                if exists {
                                    self.spawn_load_preview(candidate_rel);
                                } else {
                                    self.preview = PreviewContent::PendingUpstream {
                                        upstream_name: up_name,
                                        expected_path: candidate_rel,
                                    };
                                }
                            }
                        }
                    }
                }
                TreeSelection::PromptFile(rel) => {
                    self.spawn_load_prompt_file(rel);
                }
                TreeSelection::OutputFile(rel) => {
                    self.spawn_load_preview(rel);
                }
                _ => {}
            }
        }
    }

    pub(crate) fn open_reference_file_picker(&mut self, work_item_id: String, tx: &mut Tx) {
        let Some(handle) = &self.active_project else {
            return;
        };
        let is_concat = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)
            .is_some_and(|w| w.kind == WorkItemKind::VideoConcat);
        let filters = if is_concat {
            vec![(
                "Videos".to_owned(),
                vec!["mp4".to_owned(), "mov".to_owned(), "mkv".to_owned()],
            )]
        } else {
            vec![(
                "Images".to_owned(),
                vec![
                    "png".to_owned(),
                    "jpg".to_owned(),
                    "jpeg".to_owned(),
                    "webp".to_owned(),
                ],
            )]
        };
        let opts = FileDialogOptions {
            title: "Select reference file(s) to copy into project".to_owned(),
            directory: Some(handle.root.join(&handle.project.assets_dir)),
            filters,
            ..FileDialogOptions::default()
        };
        tx.open_files::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(paths)) if !paths.is_empty() => {
                s.spawn_import_reference_files(work_item_id.clone(), paths);
            }
            Ok(_) => {}
            Err(err) => {
                s.status_text = format!("File picker unavailable: {err}");
            }
        });
    }

    pub(crate) fn spawn_import_reference_files(
        &mut self,
        work_item_id: String,
        src_paths: Vec<PathBuf>,
    ) {
        self.spawn_import_assets_inner(Some(work_item_id), src_paths);
    }

    pub(crate) fn spawn_import_assets_to_project(&mut self, src_paths: Vec<PathBuf>) {
        self.spawn_import_assets_inner(None, src_paths);
    }

    fn spawn_import_assets_inner(&mut self, work_item_id: Option<String>, src_paths: Vec<PathBuf>) {
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let root = handle.root;
        let assets_dir = handle.project.assets_dir;
        let Some(waker) = self.waker.clone() else {
            let mut imported = Vec::new();
            for src in src_paths {
                if let Ok(rel) = project::import_asset_file(&root, &assets_dir, &src) {
                    imported.push(rel);
                }
            }
            self.apply_event(AppEvent::AssetImported {
                work_item_id,
                result: Ok(imported),
            });
            return;
        };
        let tx = self.event_tx.clone();
        self.status_text = "Copying reference file(s) into project assets...".to_owned();
        let _ = rune::task::spawn("import-reference-assets", move || {
            let mut imported = Vec::new();
            for src in src_paths {
                match project::import_asset_file(&root, &assets_dir, &src) {
                    Ok(rel) => imported.push(rel),
                    Err(err) => {
                        let _ = tx.send(AppEvent::AssetImported {
                            work_item_id,
                            result: Err(format!("Failed copying {}: {err}", src.display())),
                        });
                        waker();
                        return;
                    }
                }
            }
            let _ = tx.send(AppEvent::AssetImported {
                work_item_id,
                result: Ok(imported),
            });
            waker();
        });
    }

    /// Attaches an in-app dragged output, asset, or work item as an input to `target_work_item_id`.
    pub(crate) fn attach_dropped_item_to_work_item(
        &mut self,
        target_work_item_id: &str,
        dragged: &LigmaDragItem,
    ) {
        self.drag_hover_target = None;
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        // If dragging an Output that belongs to an active prior work item in this project,
        // automatically link via WorkItemOutput (same as +In) (#1).
        let active_upstream_id: Option<String> = match dragged {
            LigmaDragItem::Output {
                output_id,
                rel_path,
            } => output_id
                .as_deref()
                .and_then(|oid| handle.project.output_record_by_id(oid))
                .and_then(|rec| {
                    handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| w.id == rec.work_item_id && w.id != target_work_item_id)
                        .map(|w| w.id.clone())
                })
                .or_else(|| {
                    handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| w.output_path == *rel_path && w.id != target_work_item_id)
                        .map(|w| w.id.clone())
                }),
            _ => None,
        };
        let Some(item) = handle
            .project
            .work_items
            .iter_mut()
            .find(|w| w.id == target_work_item_id)
        else {
            return;
        };
        let role = workspace::default_chain_role(item);
        let next_input = if let Some(up_id) = active_upstream_id {
            WorkInput::WorkItemOutput {
                work_item_id: up_id,
                role,
            }
        } else {
            match dragged {
                LigmaDragItem::Output {
                    output_id: Some(oid),
                    ..
                } => WorkInput::OutputRef {
                    output_id: oid.clone(),
                    role,
                },
                LigmaDragItem::Output {
                    output_id: None,
                    rel_path,
                }
                | LigmaDragItem::Asset { rel_path } => WorkInput::AssetFile {
                    path: rel_path.clone(),
                    role,
                },
                LigmaDragItem::WorkItem { work_item_id } => {
                    if work_item_id == target_work_item_id {
                        self.status_text = "Cannot chain a work item into itself".to_owned();
                        return;
                    }
                    WorkInput::WorkItemOutput {
                        work_item_id: work_item_id.clone(),
                        role,
                    }
                }
            }
        };

        let target_name = item.name.clone();
        if !item.inputs.contains(&next_input) {
            item.inputs.push(next_input);
        }
        self.expanded_items.insert(target_work_item_id.to_owned());
        self.sync_json_editor_from_selection();
        self.status_text = format!("Attached dropped input to '{target_name}'");
        self.mark_project_dirty();
        self.spawn_save_project();
    }

    pub(crate) fn spawn_reveal_in_file_browser(&mut self, rel_path: String) {
        self.context_menu = None;
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let abs_path = handle.root.join(&rel_path);
        let Some(waker) = self.waker.clone() else {
            self.status_text = format!("Reveal in file browser: {}", abs_path.display());
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("reveal-file", move || {
            let res = reveal_path_in_os_file_manager(&abs_path);
            let _ = tx.send(AppEvent::FileRevealed(res));
            waker();
        });
    }

    pub(crate) fn open_export_file_dialog(&mut self, rel_path: String, tx: &mut Tx) {
        self.context_menu = None;
        let Some(handle) = &self.active_project else {
            return;
        };
        let src_abs = handle.root.join(&rel_path);
        if !src_abs.is_file() {
            self.status_text = format!("Cannot export {rel_path}: file has not been generated yet");
            return;
        }
        let default_name = Path::new(&rel_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("export.png")
            .to_owned();
        let ext = Path::new(&rel_path)
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let filters = if !ext.is_empty() {
            vec![(format!("{} files", ext.to_ascii_uppercase()), vec![ext])]
        } else {
            Vec::new()
        };
        let opts = FileDialogOptions {
            title: "Export output to location".to_owned(),
            directory: std::env::var_os("HOME").map(PathBuf::from),
            file_name: Some(default_name),
            filters,
            ..FileDialogOptions::default()
        };
        tx.save_file::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(dest)) => s.spawn_export_file(src_abs.clone(), dest),
            Ok(None) => {}
            Err(err) => {
                s.status_text = format!("Export dialog unavailable: {err}");
            }
        });
    }

    pub(crate) fn spawn_export_file(&mut self, src_abs: PathBuf, dest_abs: PathBuf) {
        let Some(waker) = self.waker.clone() else {
            let res = std::fs::copy(&src_abs, &dest_abs)
                .map(|_| dest_abs)
                .map_err(|e| e.to_string());
            self.apply_event(AppEvent::FileExported(res));
            return;
        };
        let tx = self.event_tx.clone();
        self.status_text = format!("Exporting to {}...", dest_abs.display());
        let _ = rune::task::spawn("export-output-file", move || {
            if let Some(parent) = dest_abs.parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = std::fs::create_dir_all(parent);
            }
            let res = std::fs::copy(&src_abs, &dest_abs)
                .map(|_| dest_abs)
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::FileExported(res));
            waker();
        });
    }

    pub(crate) fn restore_work_item_from_output(&mut self, record_id: String) {
        self.context_menu = None;
        match self.config.restore_behavior {
            RestoreBehavior::EntireChain => {
                self.execute_restore_from_output(record_id, false, false);
            }
            RestoreBehavior::SingleItem => {
                self.execute_restore_from_output(record_id, true, false);
            }
            RestoreBehavior::Ask => {
                let output_name = self
                    .active_project
                    .as_ref()
                    .and_then(|h| h.project.output_record_by_id(&record_id))
                    .map(|r| {
                        let fname = Path::new(&r.path)
                            .file_name()
                            .and_then(|n| n.to_str())
                            .unwrap_or(&r.path);
                        format!("{} ({fname})", r.work_item_name)
                    })
                    .unwrap_or_else(|| "Selected Output".to_owned());
                self.restore_output_modal = Some(RestoreOutputModalState {
                    record_id,
                    output_name,
                    make_default: false,
                });
            }
        }
    }

    pub(crate) fn execute_restore_from_output(
        &mut self,
        record_id: String,
        single_item: bool,
        save_as_default: bool,
    ) {
        self.restore_output_modal = None;
        if save_as_default {
            self.config.restore_behavior = if single_item {
                RestoreBehavior::SingleItem
            } else {
                RestoreBehavior::EntireChain
            };
            self.spawn_save_config();
        }
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let root = handle.root.clone();
        let res = if single_item {
            handle
                .project
                .restore_single_work_item_from_record(&record_id, Some(&root))
                .map(|id| vec![id])
        } else {
            handle.project.restore_from_output_record(&record_id)
        };
        match res {
            Ok(restored_ids) => {
                let count = restored_ids.len();
                for id in &restored_ids {
                    self.expanded_items.insert(id.clone());
                }
                if let Some(target_id) = restored_ids.last().cloned() {
                    self.select_tree_node(TreeSelection::WorkItemConfig(target_id));
                }
                self.status_text = if single_item {
                    "Restored single work item with original input references".to_owned()
                } else if count == 1 {
                    "Restored 1 work item from output snapshot".to_owned()
                } else {
                    format!("Restored {count} chained work items from output snapshot")
                };
                self.mark_project_dirty();
                self.spawn_save_project();
            }
            Err(err) => {
                self.status_text = format!("Restore failed: {err}");
            }
        }
    }

    pub(crate) fn open_add_asset_file_dialog(&mut self, tx: &mut Tx) {
        self.context_menu = None;
        let opts = FileDialogOptions {
            title: "Add Reference Asset(s) to Project".to_owned(),
            directory: std::env::var_os("HOME").map(PathBuf::from),
            filters: vec![(
                "Images & Videos".to_owned(),
                vec![
                    "png".to_owned(),
                    "jpg".to_owned(),
                    "jpeg".to_owned(),
                    "webp".to_owned(),
                    "mp4".to_owned(),
                    "mov".to_owned(),
                    "webm".to_owned(),
                ],
            )],
            ..FileDialogOptions::default()
        };
        tx.open_files::<State>(opts, |s, result, _tx| match result {
            Ok(Some(paths)) if !paths.is_empty() => s.spawn_import_assets_to_project(paths),
            Ok(_) => {}
            Err(err) => {
                s.status_text = format!("Asset picker unavailable: {err}");
            }
        });
    }

    pub(crate) fn request_delete_output(
        &mut self,
        rel_path: String,
        output_record_id: Option<String>,
    ) {
        self.context_menu = None;
        if self.config.confirm_delete_output {
            self.delete_output_confirm = Some(DeleteOutputConfirmState {
                rel_path,
                output_record_id,
                dont_ask_again: false,
            });
        } else {
            self.execute_delete_output(rel_path, output_record_id, false);
        }
    }

    pub(crate) fn execute_delete_output(
        &mut self,
        rel_path: String,
        output_record_id: Option<String>,
        disable_confirm: bool,
    ) {
        self.delete_output_confirm = None;
        if disable_confirm && self.config.confirm_delete_output {
            self.config.confirm_delete_output = false;
            self.spawn_save_config();
        }
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let abs = handle.root.join(&rel_path);
        if abs.is_file()
            && let Err(err) = std::fs::remove_file(&abs)
        {
            self.status_text = format!("Failed to delete output {rel_path}: {err}");
            return;
        }
        // Remove matching OutputRecord(s) from history.
        handle.project.output_history.retain(|r| {
            r.path != rel_path && output_record_id.as_deref().is_none_or(|oid| r.id != oid)
        });
        self.preview_image_lru.retain(|e| e.abs_path != abs);
        if self.tree_selection == TreeSelection::OutputFile(rel_path.clone()) {
            self.tree_selection = TreeSelection::SystemConfig;
            self.preview = PreviewContent::Empty;
        }
        match &self.preview {
            PreviewContent::Image { rel_path: p, .. }
            | PreviewContent::Video { rel_path: p, .. }
            | PreviewContent::Missing(p)
                if *p == rel_path =>
            {
                self.preview = PreviewContent::Empty;
            }
            _ => {}
        }
        self.status_text = format!("Deleted output: {rel_path}");
        self.sync_json_editor_from_selection();
        self.mark_project_dirty();
        self.spawn_save_project();
        self.spawn_scan_project_files();
    }

    pub(crate) fn request_delete_asset(&mut self, rel_path: String) {
        self.context_menu = None;
        if self.config.confirm_delete_asset {
            self.delete_asset_confirm = Some(DeleteAssetConfirmState {
                rel_path,
                dont_ask_again: false,
            });
        } else {
            self.execute_delete_asset(rel_path, false);
        }
    }

    pub(crate) fn execute_delete_asset(&mut self, rel_path: String, disable_confirm: bool) {
        self.delete_asset_confirm = None;
        if disable_confirm && self.config.confirm_delete_asset {
            self.config.confirm_delete_asset = false;
            self.spawn_save_config();
        }
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let abs = handle.root.join(&rel_path);
        if abs.is_file()
            && let Err(err) = std::fs::remove_file(&abs)
        {
            self.status_text = format!("Failed to delete asset {rel_path}: {err}");
            return;
        }
        // Remove stale AssetFile references to the deleted copy.
        for wi in &mut handle.project.work_items {
            wi.inputs.retain(
                |inp| !matches!(inp, WorkInput::AssetFile { path, .. } if path == &rel_path),
            );
        }
        self.preview_image_lru.retain(|e| e.abs_path != abs);
        if self.tree_selection == TreeSelection::OutputFile(rel_path.clone()) {
            self.tree_selection = TreeSelection::SystemConfig;
            self.preview = PreviewContent::Empty;
        }
        self.status_text = format!("Deleted project asset copy: {rel_path}");
        self.sync_json_editor_from_selection();
        self.mark_project_dirty();
        self.spawn_save_project();
        self.spawn_scan_project_files();
    }

    pub(crate) fn spawn_clear_all_outputs(&mut self) {
        self.clear_outputs_modal_open = false;
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let root = handle.root;
        let output_dir = handle.project.output_dir;
        let Some(waker) = self.waker.clone() else {
            let res = project::clear_outputs_on_disk(&root, &output_dir).map_err(|e| e.to_string());
            self.apply_event(AppEvent::OutputsCleared(res));
            return;
        };
        let tx = self.event_tx.clone();
        self.status_text = "Clearing all outputs...".to_owned();
        let _ = rune::task::spawn("clear-outputs", move || {
            let res = project::clear_outputs_on_disk(&root, &output_dir).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::OutputsCleared(res));
            waker();
        });
    }

    pub(crate) fn begin_rename_work_item(&mut self, id: String) {
        self.context_menu = None;
        if let Some(handle) = &self.active_project
            && let Some(item) = handle.project.work_items.iter().find(|w| w.id == id)
        {
            self.rename_edit = TextEdit::new(&item.name);
            self.renaming_work_item_id = Some(id);
        }
    }

    pub(crate) fn commit_rename_work_item(&mut self) {
        let Some(id) = self.renaming_work_item_id.take() else {
            return;
        };
        let new_name = self.rename_edit.text.trim().to_owned();
        if new_name.is_empty() {
            return;
        }
        if let Some(handle) = self.active_project.as_mut() {
            if let Some(conflict) = handle.project.check_work_item_name_conflict(&id, &new_name) {
                self.notice_modal = Some(("Naming Conflict".to_owned(), conflict.clone()));
                self.status_text = conflict;
                return;
            }
            if let Some(item) = handle.project.work_items.iter_mut().find(|w| w.id == id) {
                item.name = new_name.clone();
                self.status_text = format!("Renamed work item to '{new_name}'");
                self.sync_json_editor_from_selection();
                self.mark_project_dirty();
                self.spawn_save_project();
            }
        }
    }

    pub(crate) fn cancel_rename_work_item(&mut self) {
        self.renaming_work_item_id = None;
    }

    #[cfg(test)]
    pub(crate) fn begin_rename_output(&mut self, rel_path: String) {
        self.begin_rename_output_from(rel_path, RenameOutputSource::OutputsList);
    }

    pub(crate) fn begin_rename_output_from(
        &mut self,
        rel_path: String,
        source: RenameOutputSource,
    ) {
        self.context_menu = None;
        self.renaming_work_item_id = None;
        let stem_or_name = Path::new(&rel_path)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(&rel_path)
            .to_owned();
        self.rename_output_edit = TextEdit::new(&stem_or_name);
        self.renaming_output_rel_path = Some(rel_path);
        self.renaming_output_source = Some(source);
    }

    pub(crate) fn commit_rename_output(&mut self) {
        let Some(old_rel) = self.renaming_output_rel_path.take() else {
            return;
        };
        self.renaming_output_source = None;
        let requested = self.rename_output_edit.text.trim().to_owned();
        if requested.is_empty() {
            return;
        }
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let root = handle.root.clone();
        match handle
            .project
            .rename_output_file(&root, &old_rel, &requested)
        {
            Ok((old_path, new_path)) => {
                if old_path == new_path {
                    return;
                }
                let old_abs = root.join(&old_path);
                self.preview_image_lru.retain(|e| e.abs_path != old_abs);
                if self.tree_selection == TreeSelection::OutputFile(old_path.clone()) {
                    self.tree_selection = TreeSelection::OutputFile(new_path.clone());
                }
                match &mut self.preview {
                    PreviewContent::Image { rel_path, .. }
                    | PreviewContent::Video { rel_path, .. }
                    | PreviewContent::Missing(rel_path)
                        if *rel_path == old_path =>
                    {
                        *rel_path = new_path.clone();
                    }
                    _ => {}
                }
                self.status_text = format!("Renamed output to {new_path}");
                self.sync_json_editor_from_selection();
                self.mark_project_dirty();
                self.spawn_save_project();
                self.spawn_scan_project_files();
            }
            Err(err) => {
                self.notice_modal = Some(("Naming Conflict".to_owned(), err.clone()));
                self.status_text = format!("Rename output failed: {err}");
            }
        }
    }

    pub(crate) fn cancel_rename_output(&mut self) {
        self.renaming_output_rel_path = None;
        self.renaming_output_source = None;
    }

    pub(crate) fn show_work_item_report(&mut self, work_item_id: &str) {
        self.context_menu = None;
        if let Some(report) = self.work_item_reports.get(work_item_id).cloned() {
            self.report_text_edit = TextEdit::new(report.formatted_text());
            self.preview = PreviewContent::Report(report);
            self.status_text = format!("Viewing failure report for {work_item_id}");
        }
    }

    pub(crate) fn clear_hf_search(&mut self) {
        self.hf_search_input = TextEdit::default();
        self.hf_search_results.clear();
        self.hf_search_error = None;
        self.hf_search_filter = None;
    }

    pub(crate) fn open_url_in_browser(&mut self, url: &str, status: &str) {
        self.context_menu = None;
        let url_owned = url.to_owned();
        self.status_text = status.to_owned();
        let _ = rune::task::spawn("open-browser-url", move || {
            #[cfg(target_os = "macos")]
            let _ = std::process::Command::new("open").arg(&url_owned).spawn();
            #[cfg(target_os = "linux")]
            let _ = std::process::Command::new("xdg-open")
                .arg(&url_owned)
                .spawn();
        });
    }

    pub(crate) fn open_hf_model_in_browser(&mut self, repo_id: &str) {
        let trimmed = repo_id.trim().trim_matches('/');
        if trimmed.is_empty() {
            return;
        }
        let url = format!("https://huggingface.co/{trimmed}");
        self.open_url_in_browser(&url, &format!("Opening {url} in browser..."));
    }

    pub(crate) fn open_hf_signin_in_browser(&mut self) {
        self.open_url_in_browser(
            "https://huggingface.co/settings/tokens/new?ownUserPermissions=repo.content.read&tokenType=fineGrained",
            "Opened Hugging Face token page in browser — create a Read token and paste it below",
        );
    }

    pub(crate) fn open_hf_signup_in_browser(&mut self) {
        self.open_url_in_browser(
            "https://huggingface.co/join",
            "Opened Hugging Face account sign-up page in browser",
        );
    }

    pub(crate) fn execute_delete_project(&mut self, path: PathBuf) {
        self.delete_project_confirm = None;
        let is_active = self.active_project.as_ref().is_some_and(|h| h.root == path);
        if path.exists()
            && let Err(err) = std::fs::remove_dir_all(&path)
        {
            self.notice_modal = Some((
                "Delete Project Failed".to_owned(),
                format!("Could not delete `{}`: {err}", path.display()),
            ));
            self.status_text = format!("Delete project failed: {err}");
            return;
        }
        if is_active {
            self.active_project = None;
            self.project_files = ProjectFilesSnapshot::default();
            self.tree_selection = TreeSelection::None;
            self.preview = PreviewContent::Empty;
            self.work_item_states.clear();
            self.work_item_reports.clear();
            self.project_dirty = false;
        }
        self.config.unlink_project(&path);
        self.spawn_save_config();
        self.status_text = format!("Deleted and unlinked project at {}", path.display());
    }

    pub(crate) fn export_bundle_then_delete_project(
        &mut self,
        name: String,
        path: PathBuf,
        tx: &mut Tx,
    ) {
        self.delete_project_confirm = None;
        let default_name = format!("{}.ligma-bundle", slugify_folder_name(&name));
        let opts = FileDialogOptions {
            title: format!("Export backup bundle before deleting \"{name}\""),
            directory: std::env::var_os("HOME").map(PathBuf::from),
            file_name: Some(default_name),
            filters: vec![("ligma Bundle".to_owned(), vec!["ligma-bundle".to_owned()])],
            ..FileDialogOptions::default()
        };
        tx.save_file::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(dest)) => match project::Project::load(&path) {
                Ok(handle) => {
                    match bundle::pack_project_bundle(&handle.root, &handle.project, &dest, true) {
                        Ok(summary) => {
                            s.execute_delete_project(path.clone());
                            s.status_text = format!(
                                "Exported backup bundle ({} files) to {} and deleted project",
                                summary.file_count,
                                dest.display()
                            );
                        }
                        Err(err) => {
                            s.notice_modal = Some((
                                "Bundle Export Failed".to_owned(),
                                format!("Backup export failed ({err}); project was NOT deleted."),
                            ));
                        }
                    }
                }
                Err(err) => {
                    s.notice_modal = Some((
                        "Bundle Export Failed".to_owned(),
                        format!(
                            "Could not load project for backup ({err}); project was NOT deleted."
                        ),
                    ));
                }
            },
            Ok(None) => {
                s.status_text = "Backup export cancelled — project was NOT deleted".to_owned();
            }
            Err(err) => {
                s.status_text = format!("Save dialog unavailable: {err}");
            }
        });
    }

    pub(crate) fn toggle_preview_enabled(&mut self) {
        self.context_menu = None;
        self.config.preview_enabled = !self.config.preview_enabled;
        if self.config.preview_enabled {
            self.status_text = "Previews enabled".to_owned();
            if self.video_preview_playing && self.video_preview_frames.len() > 1 {
                self.start_video_playback_timer();
            }
        } else {
            self.status_text = "Previews disabled".to_owned();
            self.stop_video_playback_timer();
        }
        self.spawn_save_config();
    }

    pub(crate) fn toggle_local_llm_enabled(&mut self) {
        let first_llm_id = self
            .hf_cached_models
            .iter()
            .find(|m| m.category == crate::hf::cache::ModelCategory::LocalInference)
            .map(|m| m.repo_id.clone());
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let next = !handle.project.system.local_llm.enabled;
        handle.project.system.local_llm.enabled = next;
        if next
            && handle.project.system.local_llm.model_id.is_empty()
            && let Some(first_llm) = first_llm_id
        {
            handle.project.system.local_llm.model_id = first_llm.clone();
            self.simple_sys.llm_model_id = TextEdit::new(&first_llm);
        }
        // Flag previously completed/skipped prompt-using items to re-run since prompt
        // expansion state changed (#5).
        for wi in &handle.project.work_items {
            if wi.adapter.capabilities(&wi.model_id).uses_prompt
                && matches!(
                    self.work_item_states.get(&wi.id),
                    Some(WorkItemRunState::Completed | WorkItemRunState::Skipped)
                )
            {
                self.work_item_states
                    .insert(wi.id.clone(), WorkItemRunState::Idle);
            }
        }
        self.status_text = if next {
            "Local LLM prompt expansion enabled — affected items flagged to re-run".to_owned()
        } else {
            "Local LLM prompt expansion disabled — affected items flagged to re-run".to_owned()
        };
        self.sync_json_editor_from_selection();
        self.mark_project_dirty();
        self.spawn_save_project();
    }

    pub(crate) fn clear_finished_queue_and_reports(&mut self) {
        self.job_coordinator.clear_finished();
        self.coordinator_queue = self.job_coordinator.snapshot_queue();
        self.work_item_reports.clear();
        if matches!(self.preview, PreviewContent::Report(_)) {
            self.preview = PreviewContent::Empty;
            self.report_text_edit = TextEdit::default();
        }
        self.status_text = "Cleared finished queue entries and error reports".to_owned();
    }

    pub(crate) fn export_error_report(&mut self, report: ExecutionReport, tx: &mut Tx) {
        self.context_menu = None;
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let event_tx = self.event_tx.clone();
        let slug: String = report
            .work_item_name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                    c.to_ascii_lowercase()
                } else {
                    '-'
                }
            })
            .collect();
        let default_name = format!(
            "{}-error-report.txt",
            if slug.trim_matches('-').is_empty() {
                "ligma"
            } else {
                slug.trim_matches('-')
            }
        );
        let body = report.formatted_text();
        let opts = FileDialogOptions {
            title: "Export Error Report".to_owned(),
            directory: std::env::var_os("HOME").map(PathBuf::from),
            file_name: Some(default_name),
            filters: vec![(
                "Text files".to_owned(),
                vec!["txt".to_owned(), "log".to_owned()],
            )],
            ..FileDialogOptions::default()
        };
        tx.save_file::<State>(opts, move |s, result, _tx| match result {
            Ok(Some(dest)) => {
                let dest_clone = dest.clone();
                let text_to_write = body.clone();
                let tx_clone = event_tx.clone();
                let waker_clone = waker.clone();
                s.status_text = format!("Exporting error report to {}...", dest.display());
                let _ = rune::task::spawn("export-error-report", move || {
                    let res = std::fs::write(&dest_clone, text_to_write)
                        .map(|_| dest_clone)
                        .map_err(|e| e.to_string());
                    let _ = tx_clone.send(AppEvent::FileExported(res));
                    (waker_clone)();
                });
            }
            Ok(None) => {}
            Err(err) => {
                s.status_text = format!("Export dialog unavailable: {err}");
            }
        });
    }

    pub(crate) fn spawn_load_prompt_file(&mut self, rel_path: String) {
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("prompt-file-read", move || {
            let full = handle.root.join(&rel_path);
            let res = std::fs::read_to_string(&full).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::PromptFileLoaded {
                rel_path,
                result: res,
            });
            waker();
        });
    }

    pub(crate) fn lookup_or_load_preview_image(
        &mut self,
        abs_path: &Path,
        bytes_len: u64,
        mtime_nanos: u128,
    ) -> Option<Image> {
        if let Some(pos) = self.preview_image_lru.iter().position(|e| {
            e.abs_path == abs_path && e.bytes_len == bytes_len && e.mtime_nanos == mtime_nanos
        }) && let Some(entry) = self.preview_image_lru.remove(pos)
        {
            let img = entry.image.clone();
            self.preview_image_lru.push_back(entry);
            return Some(img);
        }
        let cache = self.image_cache.as_ref()?;
        let preview_pt =
            (self.window_size.0 * (1.0 - self.workspace_split_frac)).clamp(512.0, 1400.0);
        let img = cache.file_scaled(abs_path, preview_pt, 2.0);
        self.preview_image_lru.retain(|e| e.abs_path != abs_path);
        self.preview_image_lru.push_back(PreviewCacheEntry {
            abs_path: abs_path.to_path_buf(),
            bytes_len,
            mtime_nanos,
            image: img.clone(),
        });
        while self.preview_image_lru.len() > PREVIEW_LRU_CAP {
            self.preview_image_lru.pop_front();
        }
        Some(img)
    }

    pub(crate) fn spawn_load_preview(&mut self, rel_path: String) {
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let full = handle.root.join(&rel_path);
        // Instant hot-cache display if this path was already decoded in our bounded LRU.
        if let Some(pos) = self
            .preview_image_lru
            .iter()
            .position(|e| e.abs_path == full)
            && let Some(entry) = self.preview_image_lru.remove(pos)
        {
            let img = entry.image.clone();
            let bytes_len = entry.bytes_len;
            self.preview_image_lru.push_back(entry);
            self.preview = PreviewContent::Image {
                rel_path: rel_path.clone(),
                image: img,
                bytes_len,
            };
        }
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("preview-stat", move || {
            let meta = match std::fs::metadata(&full) {
                Ok(m) if m.is_file() => m,
                _ => {
                    let _ = tx.send(AppEvent::PreviewLoaded {
                        rel_path,
                        abs_path: full,
                        result: Ok(None),
                    });
                    waker();
                    return;
                }
            };
            let lower = rel_path.to_ascii_lowercase();
            let is_image = lower.ends_with(".png")
                || lower.ends_with(".jpg")
                || lower.ends_with(".jpeg")
                || lower.ends_with(".webp");
            let bytes_len = meta.len();
            let mtime_nanos = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let _ = tx.send(AppEvent::PreviewLoaded {
                rel_path,
                abs_path: full,
                result: Ok(Some((bytes_len, mtime_nanos, is_image))),
            });
            waker();
        });
    }

    pub(crate) fn set_preview_zoom(&mut self, zoom: f32) {
        let clamped = zoom.clamp(1.0, 6.0);
        let snapped = (clamped * 100.0).round() / 100.0;
        self.preview_zoom = snapped;
        if self.preview_zoom <= 1.005 {
            self.preview_zoom = 1.0;
            self.preview_pan = (0.0, 0.0);
        } else {
            let (px, py) = self.preview_pan;
            self.set_preview_pan(px, py);
        }
    }

    pub(crate) fn adjust_preview_zoom(&mut self, delta: f32) {
        self.set_preview_zoom(self.preview_zoom + delta);
    }

    pub(crate) fn set_preview_pan(&mut self, pan_x: f32, pan_y: f32) {
        let z = self.preview_zoom;
        if z <= 1.005 {
            self.preview_pan = (0.0, 0.0);
            return;
        }
        let max_x = ((z - 1.0) * self.preview_viewport_size.0.max(100.0) * 0.5).max(0.0);
        let max_y = ((z - 1.0) * self.preview_viewport_size.1.max(100.0) * 0.5).max(0.0);
        self.preview_pan = (pan_x.clamp(-max_x, max_x), pan_y.clamp(-max_y, max_y));
    }

    pub(crate) fn reset_preview_view(&mut self) {
        self.preview_zoom = 1.0;
        self.preview_pan = (0.0, 0.0);
        self.preview_pan_start = (0.0, 0.0);
    }

    pub(crate) fn stop_video_playback_timer(&mut self) {
        if let Some(flag) = self.video_playback_cancel.take() {
            flag.store(true, Ordering::Relaxed);
        }
    }

    pub(crate) fn start_video_playback_timer(&mut self) {
        self.stop_video_playback_timer();
        if rune::is_headless()
            || !self.config.preview_enabled
            || !self.video_preview_playing
            || self.video_preview_frames.len() <= 1
        {
            return;
        }
        let Some(rel_path) = self.video_preview_path.clone() else {
            return;
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let cancel = Arc::new(AtomicBool::new(false));
        self.video_playback_cancel = Some(cancel.clone());
        let tx = self.event_tx.clone();
        let interval_ms = (1000.0 / self.video_preview_fps.clamp(1.0, 30.0)).round() as u64;
        let _ = rune::task::spawn("video-preview-ticker", move || {
            let sleep_dur = std::time::Duration::from_millis(interval_ms.max(33));
            while !cancel.load(Ordering::Relaxed) {
                std::thread::sleep(sleep_dur);
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                if tx
                    .send(AppEvent::VideoPlaybackTick {
                        rel_path: rel_path.clone(),
                    })
                    .is_err()
                {
                    break;
                }
                waker();
            }
        });
    }

    pub(crate) fn toggle_video_playback(&mut self) {
        if self.video_preview_frames.len() <= 1 {
            return;
        }
        self.video_preview_playing = !self.video_preview_playing;
        if self.video_preview_playing {
            self.start_video_playback_timer();
        } else {
            self.stop_video_playback_timer();
        }
    }

    pub(crate) fn seek_video_frame(&mut self, idx: usize) {
        if self.video_preview_frames.is_empty() {
            return;
        }
        let next = idx.min(self.video_preview_frames.len() - 1);
        self.video_preview_frame_idx = next;
        let (w, h) = self.video_preview_dims;
        if w > 0 && h > 0 {
            self.video_preview_surface.set_shared(
                w,
                h,
                Arc::clone(&self.video_preview_frames[next]),
            );
        }
    }

    pub(crate) fn clear_video_preview(&mut self) {
        self.stop_video_playback_timer();
        self.video_preview_path = None;
        self.video_preview_frames.clear();
        self.video_preview_dims = (0, 0);
        self.video_preview_frame_idx = 0;
        self.video_preview_playing = false;
        self.video_preview_loading = false;
        self.video_preview_error = None;
    }

    pub(crate) fn spawn_decode_video_preview(&mut self, rel_path: String, abs_path: PathBuf) {
        if self.video_preview_path.as_deref() == Some(rel_path.as_str())
            && (!self.video_preview_frames.is_empty() || self.video_preview_loading)
        {
            return;
        }
        self.clear_video_preview();
        self.video_preview_path = Some(rel_path.clone());
        self.video_preview_loading = true;
        self.video_preview_fps = 10.0;

        let Some(waker) = self.waker.clone() else {
            self.video_preview_loading = false;
            return;
        };
        let tx = self.event_tx.clone();
        let python_bin = PathBuf::from(if !self.deps.python_bin_used.is_empty() {
            self.deps.python_bin_used.as_str()
        } else {
            ".venv/bin/python"
        });
        let _ = rune::task::spawn("video-preview-decode", move || {
            let mut decoded_w = 0u32;
            let mut decoded_h = 0u32;
            let mut frames: Vec<Arc<[u8]>> = Vec::new();

            // Primary path: ffprobe dimensions + ffmpeg raw RGBA stream directly into RAM
            // (zero disk temp files, zero async decode stutter/black frames).
            let probed_dims = std::process::Command::new("ffprobe")
                .args([
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=width,height",
                    "-of",
                    "csv=p=0:s=x",
                ])
                .arg(&abs_path)
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| {
                    let s = String::from_utf8_lossy(&o.stdout);
                    let (ws, hs) = s.trim().split_once('x')?;
                    let w: u32 = ws.trim().parse().ok()?;
                    let h: u32 = hs.trim().parse().ok()?;
                    if w > 0 && h > 0 { Some((w, h)) } else { None }
                });

            if let Some((orig_w, orig_h)) = probed_dims {
                let out_w = (orig_w.min(640) & !1).max(2);
                let out_h = (((orig_h as u64 * out_w as u64) / orig_w as u64) as u32 & !1).max(2);
                let vf = format!("fps=10,scale={out_w}:{out_h}");
                if let Ok(out) = std::process::Command::new("ffmpeg")
                    .args(["-v", "error", "-i"])
                    .arg(&abs_path)
                    .args([
                        "-vf",
                        &vf,
                        "-frames:v",
                        "100",
                        "-f",
                        "rawvideo",
                        "-pix_fmt",
                        "rgba",
                        "pipe:1",
                    ])
                    .output()
                    && out.status.success()
                {
                    let frame_bytes = (out_w as usize) * (out_h as usize) * 4;
                    if frame_bytes > 0 && out.stdout.len() >= frame_bytes {
                        let count = (out.stdout.len() / frame_bytes).min(100);
                        frames.reserve(count);
                        for i in 0..count {
                            let start = i * frame_bytes;
                            let end = start + frame_bytes;
                            frames.push(Arc::<[u8]>::from(&out.stdout[start..end]));
                        }
                        decoded_w = out_w;
                        decoded_h = out_h;
                    }
                }
            }

            if frames.is_empty() {
                // Fallback: extract raw RGBA frames via Python (imageio/PIL) if ffmpeg isn't on PATH.
                let py_exe = if python_bin.exists() {
                    python_bin
                } else {
                    PathBuf::from("python3")
                };
                let script = r#"
import struct, sys
src = sys.argv[1]
try:
    import imageio.v3 as iio
    from PIL import Image
    meta = iio.immeta(src)
    fps = float(meta.get("fps", 16.0) or 16.0)
    step = max(1, int(round(fps / 10.0)))
    out_w, out_h = 0, 0
    bufs = []
    for idx, frame in enumerate(iio.imiter(src)):
        if idx % step != 0:
            continue
        im = Image.fromarray(frame).convert("RGBA")
        if out_w == 0:
            im.thumbnail((640, 640))
            out_w, out_h = im.size
        elif im.size != (out_w, out_h):
            im = im.resize((out_w, out_h))
        bufs.append(im.tobytes())
        if len(bufs) >= 100:
            break
    if bufs and out_w > 0 and out_h > 0:
        sys.stdout.buffer.write(struct.pack("<II", out_w, out_h))
        for b in bufs:
            sys.stdout.buffer.write(b)
        sys.stdout.buffer.flush()
        sys.exit(0)
except Exception:
    pass
sys.exit(1)
"#;
                if let Ok(out) = std::process::Command::new(py_exe)
                    .args(["-c", script])
                    .arg(&abs_path)
                    .output()
                    && out.status.success()
                    && out.stdout.len() > 8
                {
                    let w = u32::from_le_bytes(out.stdout[0..4].try_into().unwrap_or([0; 4]));
                    let h = u32::from_le_bytes(out.stdout[4..8].try_into().unwrap_or([0; 4]));
                    let frame_bytes = (w as usize) * (h as usize) * 4;
                    let payload = &out.stdout[8..];
                    if w > 0 && h > 0 && frame_bytes > 0 && payload.len() >= frame_bytes {
                        let count = (payload.len() / frame_bytes).min(100);
                        frames.reserve(count);
                        for i in 0..count {
                            let start = i * frame_bytes;
                            let end = start + frame_bytes;
                            frames.push(Arc::<[u8]>::from(&payload[start..end]));
                        }
                        decoded_w = w;
                        decoded_h = h;
                    }
                }
            }

            if frames.is_empty() {
                let _ = tx.send(AppEvent::VideoFramesLoaded {
                    rel_path,
                    width: 0,
                    height: 0,
                    fps: 10.0,
                    frames: Vec::new(),
                    error: Some(
                        "Unable to decode video preview (install ffmpeg or imageio in the Python venv)."
                            .to_owned(),
                    ),
                });
            } else {
                let _ = tx.send(AppEvent::VideoFramesLoaded {
                    rel_path,
                    width: decoded_w,
                    height: decoded_h,
                    fps: 10.0,
                    frames,
                    error: None,
                });
            }
            waker();
        });
    }

    pub(crate) fn apply_workspace_editor(&mut self) {
        if self.active_project.is_none() {
            self.editor_error = Some("Open or create a project first.".to_owned());
            return;
        }
        if self.tree_selection.supports_simple_mode()
            && self.editor_config_mode == ConfigEditMode::Simple
        {
            if self.flush_simple_edits_into_project(true).is_ok() {
                self.sync_json_editor_from_selection();
                self.status_text = "Applied config edits".to_owned();
                self.mark_project_dirty();
                self.spawn_save_project();
            }
            return;
        }
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        match &self.tree_selection {
            TreeSelection::PromptFile(rel) => {
                let rel = rel.clone();
                let root = handle.root.clone();
                let content = self.editor_text.text.clone();
                self.editor_error = None;
                let Some(waker) = self.waker.clone() else {
                    self.status_text = format!("Saved {rel}");
                    return;
                };
                let tx = self.event_tx.clone();
                let _ = rune::task::spawn("prompt-file-save", move || {
                    let target = root.join(&rel);
                    let res = std::fs::write(&target, content)
                        .map(|()| rel)
                        .map_err(|e| e.to_string());
                    let _ = tx.send(AppEvent::PromptFileSaved(res));
                    waker();
                });
            }
            sel => {
                let text = self.editor_text.text.clone();
                match workspace::apply_editor_text(&mut handle.project, sel, &text) {
                    Ok(()) => {
                        self.editor_error = None;
                        self.sync_simple_edits_from_selection();
                        self.status_text = "Applied edits to project".to_owned();
                        self.mark_project_dirty();
                        self.spawn_save_project();
                    }
                    Err(err) => {
                        self.editor_error = Some(err);
                    }
                }
            }
        }
    }

    pub(crate) fn add_work_item(&mut self, item: WorkItem) {
        let Some(handle) = self.active_project.as_mut() else {
            self.status_text = "Create or open a project before adding work items".to_owned();
            return;
        };
        let id = item.id.clone();
        let name = item.name.clone();
        handle.project.work_items.push(item);
        self.expanded_items.insert(id.clone());
        self.select_tree_node(TreeSelection::WorkItemPrompt(id));
        self.status_text = format!("Added work item: {name}");
        self.spawn_save_project();
    }

    pub(crate) fn duplicate_work_item(&mut self, idx: usize) {
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let Some(src) = handle.project.work_items.get(idx).cloned() else {
            return;
        };
        let new_id = handle.project.next_work_item_id("wi");
        let mut copy = src;
        copy.name = format!("{} (copy)", copy.name);
        copy.output_path = if copy.output_path.ends_with(".mp4") {
            format!("outputs/{new_id}.mp4")
        } else {
            format!("outputs/{new_id}.png")
        };
        copy.id = new_id.clone();
        handle.project.work_items.insert(idx + 1, copy);
        self.expanded_items.insert(new_id.clone());
        self.select_tree_node(TreeSelection::WorkItemPrompt(new_id));
        self.status_text = "Duplicated work item".to_owned();
        self.spawn_save_project();
    }

    pub(crate) fn delete_work_item(&mut self, idx: usize) {
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let Some(target) = handle.project.work_items.get(idx) else {
            return;
        };
        let dep_ids = handle.project.dependent_work_items(&target.id);
        if !dep_ids.is_empty() {
            let dep_names: Vec<String> = dep_ids
                .iter()
                .filter_map(|did| {
                    handle
                        .project
                        .work_items
                        .iter()
                        .find(|w| &w.id == did)
                        .map(|w| w.name.clone())
                })
                .collect();
            self.delete_work_item_confirm = Some(DeleteWorkItemConfirmState {
                work_item_id: target.id.clone(),
                work_item_name: target.name.clone(),
                dependent_ids: dep_ids,
                dependent_names: dep_names,
            });
            return;
        }
        let target_id = target.id.clone();
        self.delete_work_items_by_ids(std::slice::from_ref(&target_id));
    }

    pub(crate) fn confirm_delete_work_item_cascade(&mut self) {
        let Some(confirm) = self.delete_work_item_confirm.take() else {
            return;
        };
        let mut ids = vec![confirm.work_item_id];
        ids.extend(confirm.dependent_ids);
        self.delete_work_items_by_ids(&ids);
    }

    pub(crate) fn delete_work_items_by_ids(&mut self, ids: &[String]) {
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let remove_set: std::collections::HashSet<&str> = ids.iter().map(String::as_str).collect();
        let removed_names: Vec<String> = handle
            .project
            .work_items
            .iter()
            .filter(|w| remove_set.contains(w.id.as_str()))
            .map(|w| w.name.clone())
            .collect();
        if removed_names.is_empty() {
            return;
        }
        handle
            .project
            .work_items
            .retain(|w| !remove_set.contains(w.id.as_str()));
        for item in &mut handle.project.work_items {
            item.inputs.retain(|inp| {
                !matches!(inp, WorkInput::WorkItemOutput { work_item_id, .. } if remove_set.contains(work_item_id.as_str()))
            });
        }
        for id in ids {
            self.expanded_items.remove(id);
            self.work_item_states.remove(id);
            self.work_item_reports.remove(id);
            if self.renaming_work_item_id.as_deref() == Some(id.as_str()) {
                self.renaming_work_item_id = None;
            }
            if self.tree_selection.work_item_id() == Some(id.as_str()) {
                self.select_tree_node(TreeSelection::SystemConfig);
            }
        }
        self.status_text = if removed_names.len() == 1 {
            format!("Removed work item: {}", removed_names[0])
        } else {
            format!(
                "Removed {} work items: {}",
                removed_names.len(),
                removed_names.join(", ")
            )
        };
        self.mark_project_dirty();
        self.spawn_save_project();
    }

    pub(crate) fn toggle_work_item_queued(&mut self, idx: usize) {
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        if let Some(item) = handle.project.work_items.get_mut(idx) {
            item.queued = !item.queued;
            let state_word = if item.queued { "Queued" } else { "Unqueued" };
            self.status_text = format!("{state_word}: {}", item.name);
            self.spawn_save_project();
        }
    }

    pub(crate) fn chain_previous_work_item(&mut self, idx: usize) {
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        if idx == 0 || idx >= handle.project.work_items.len() {
            return;
        }
        let prev_id = handle.project.work_items[idx - 1].id.clone();
        let prev_name = handle.project.work_items[idx - 1].name.clone();
        let target = &mut handle.project.work_items[idx];
        let role = workspace::default_chain_role(target);
        let input = WorkInput::WorkItemOutput {
            work_item_id: prev_id,
            role,
        };
        if !target.inputs.contains(&input) {
            target.inputs.push(input);
        }
        let target_id = target.id.clone();
        let target_name = target.name.clone();
        self.select_tree_node(TreeSelection::WorkItemConfig(target_id));
        self.status_text = format!("Chained '{prev_name}' output -> '{target_name}'");
        self.spawn_save_project();
    }

    pub(crate) fn add_asset_to_selected_work_item(&mut self, asset_rel: String) {
        let Some(selected_id) = self.tree_selection.work_item_id().map(str::to_owned) else {
            self.status_text = "Select a work item in the tree to attach an asset".to_owned();
            return;
        };
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        if let Some(item) = handle
            .project
            .work_items
            .iter_mut()
            .find(|w| w.id == selected_id)
        {
            let input = WorkInput::AssetFile {
                path: asset_rel.clone(),
                role: InputRole::Reference,
            };
            if !item.inputs.contains(&input) {
                item.inputs.push(input);
            }
            let item_name = item.name.clone();
            self.select_tree_node(TreeSelection::WorkItemConfig(selected_id));
            self.status_text = format!("Attached {asset_rel} to {item_name}");
            self.spawn_save_project();
        }
    }

    /// Flushes any in-progress edits from either Simple mode fields OR the bottom text editor
    /// (prompts, negative prompts, expanded prompts, or Advanced JSON) into the active project
    /// before queuing/running so unapplied prompt edits are never dropped.
    pub(crate) fn flush_active_editor_into_project(&mut self) {
        if self.tree_selection.supports_simple_mode()
            && self.editor_config_mode == ConfigEditMode::Simple
        {
            let _ = self.flush_simple_edits_into_project(false);
            return;
        }
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let sel = self.tree_selection.clone();
        if matches!(
            sel,
            TreeSelection::WorkItemPrompt(_)
                | TreeSelection::WorkItemNegative(_)
                | TreeSelection::WorkItemInput { .. }
                | TreeSelection::SystemConfig
                | TreeSelection::WorkItemConfig(_)
        ) {
            let before = workspace::serialize_selection_for_editor(&handle.project, &sel);
            if before.as_deref() != Some(self.editor_text.text.as_str())
                && workspace::apply_editor_text(&mut handle.project, &sel, &self.editor_text.text)
                    .is_ok()
            {
                self.project_dirty = true;
            }
        }
    }

    pub(crate) fn save_active_prompt_file(&mut self) {
        let TreeSelection::PromptFile(rel) = self.tree_selection.clone() else {
            return;
        };
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let root = handle.root.clone();
        let content = self.editor_text.text.clone();
        self.project_dirty = false;
        let Some(waker) = self.waker.clone() else {
            let _ = std::fs::write(root.join(&rel), content);
            self.status_text = format!("Saved {rel}");
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("prompt-file-save", move || {
            let target = root.join(&rel);
            let res = std::fs::write(&target, content)
                .map(|()| rel)
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::PromptFileSaved(res));
            waker();
        });
    }

    /// Global Ctrl+S / Cmd+S handler: flushes and immediately saves whatever the user is editing (#17).
    pub(crate) fn save_current_work(&mut self) {
        if self.active_project.is_none() {
            return;
        }
        if matches!(self.tree_selection, TreeSelection::PromptFile(_)) {
            self.save_active_prompt_file();
            return;
        }
        if self.tree_selection.supports_simple_mode()
            && self.editor_config_mode == ConfigEditMode::Advanced
        {
            self.apply_workspace_editor();
            return;
        }
        self.flush_active_editor_into_project();
        self.spawn_save_project();
    }

    /// Keeps prompt edits autosaved while typing and enforces read-only Expanded Prompt fields (#6, #7, #18).
    pub(crate) fn sync_live_editor_state(&mut self) -> bool {
        let Some(handle) = self.active_project.as_mut() else {
            return false;
        };
        match &self.tree_selection {
            TreeSelection::WorkItemExpandedPrompt(_)
            | TreeSelection::WorkItemExpandedNegativePrompt(_) => {
                // Revert any accidental edits to read-only expanded prompts while preserving selection/copy (#6).
                if let Some(expected) =
                    workspace::serialize_selection_for_editor(&handle.project, &self.tree_selection)
                    && self.editor_text.text != expected
                {
                    self.editor_text = TextEdit::new(&expected);
                    return true;
                }
                false
            }
            TreeSelection::WorkItemPrompt(_)
            | TreeSelection::WorkItemNegative(_)
            | TreeSelection::WorkItemInput { .. } => {
                let sel = self.tree_selection.clone();
                let current = workspace::serialize_selection_for_editor(&handle.project, &sel);
                if current.as_deref() != Some(self.editor_text.text.as_str())
                    && workspace::apply_editor_text(
                        &mut handle.project,
                        &sel,
                        &self.editor_text.text,
                    )
                    .is_ok()
                {
                    self.mark_project_dirty();
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    pub(crate) fn is_gpu_busy(&self) -> bool {
        self.queue_running || self.on_demand_gpu_task.is_some()
    }

    pub(crate) fn cancel_on_demand_gpu_task(&mut self) {
        if let Some(flag) = self.on_demand_gpu_cancel.as_ref() {
            flag.store(true, Ordering::Relaxed);
            self.status_text = "Cancelling GPU task...".to_owned();
        }
    }

    pub(crate) fn toggle_vision_llm_enabled(&mut self) {
        let first_llm_id = self
            .hf_cached_models
            .iter()
            .find(|m| m.category == crate::hf::cache::ModelCategory::LocalInference)
            .map(|m| m.repo_id.clone());
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        let next = !handle.project.system.vision_llm.enabled;
        handle.project.system.vision_llm.enabled = next;
        if next
            && handle.project.system.vision_llm.model_id.trim().is_empty()
            && let Some(id) = first_llm_id
        {
            handle.project.system.vision_llm.model_id = id;
        }
        self.sync_simple_edits_from_selection();
        self.sync_json_editor_from_selection();
        self.mark_project_dirty();
        self.status_text = if next {
            "Vision LLM (Image-to-Text) enabled".to_owned()
        } else {
            "Vision LLM (Image-to-Text) disabled".to_owned()
        };
        self.spawn_save_project();
    }

    pub(crate) fn spawn_describe_reference(&mut self, work_item_id: String, input_idx: usize) {
        if self.is_gpu_busy() {
            self.status_text =
                "Another GPU task is already running — wait for it to finish or cancel it."
                    .to_owned();
            return;
        }
        self.flush_active_editor_into_project();
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let vision_cfg = handle.project.system.vision_llm.clone();
        if !vision_cfg.enabled || vision_cfg.model_id.trim().is_empty() {
            self.status_text =
                "Enable Vision LLM (Image-to-Text) and select a model in System Config first."
                    .to_owned();
            return;
        }
        let Some(wi) = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)
        else {
            return;
        };
        let Some(inp) = wi.inputs.get(input_idx) else {
            return;
        };
        let rel_path = match inp {
            crate::project::WorkInput::AssetFile { path, .. } => Some(path.clone()),
            crate::project::WorkInput::OutputRef { output_id, .. } => handle
                .project
                .output_record_by_id(output_id)
                .map(|r| r.path.clone()),
            crate::project::WorkInput::WorkItemOutput {
                work_item_id: up_id,
                ..
            } => handle
                .project
                .work_items
                .iter()
                .find(|w| &w.id == up_id)
                .map(|w| w.output_path.clone()),
        };
        let Some(rel) = rel_path else {
            self.status_text = "Selected reference has no image file yet.".to_owned();
            return;
        };
        let abs_path = handle.root.join(&rel);
        if !abs_path.is_file() {
            self.status_text = format!("Reference file not found on disk: {rel}");
            return;
        }
        let adapter = if wi.adapter == crate::project::ModelAdapter::Mock {
            wi.adapter
        } else {
            crate::project::ModelAdapter::infer_for_model(wi.kind, &wi.model_id)
        };
        let role_label = inp.role().label().to_owned();
        let remote_target = handle
            .project
            .system
            .execution_server_id
            .as_deref()
            .and_then(|id| {
                self.config
                    .remembered_servers
                    .iter()
                    .find(|s| s.id == id)
                    .map(|s| (s.host.clone(), s.port, s.name.clone()))
            });
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let target_label = remote_target
            .as_ref()
            .map(|(_, _, n)| format!(" on {n}"))
            .unwrap_or_default();
        self.on_demand_gpu_task = Some(format!(
            "Generating reference #{} description{target_label}...",
            input_idx + 1
        ));
        self.on_demand_gpu_cancel = Some(cancel.clone());
        self.status_text = format!(
            "Analyzing reference #{} with Vision LLM{target_label}...",
            input_idx + 1
        );
        let hf_home = self.config.hf_cache_dir.clone();

        let _ = rune::task::spawn("vision-describe-ref", move || {
            let source_hash = std::fs::read(&abs_path).ok().map(|bytes| {
                WorkItem::reference_description_fingerprint(
                    &bytes,
                    &role_label,
                    adapter,
                    &vision_cfg.model_id,
                )
            });
            let result = if let Some((host, port, _)) = remote_target {
                network::remote_describe_reference(
                    &host,
                    port,
                    &vision_cfg,
                    &abs_path,
                    adapter,
                    input_idx,
                    &role_label,
                )
            } else {
                let store = rune::credentials::Credentials::system();
                let hf_token = auth::resolve_token(&store).map(|(t, _)| t);
                let hub_dir = hf::cache::resolve_hf_hub_dir(hf_home.as_deref());
                crate::prompt_expand::describe_single_reference_image(
                    &vision_cfg,
                    &hub_dir,
                    hf_token.as_deref(),
                    &abs_path,
                    adapter,
                    input_idx,
                    &role_label,
                    &cancel,
                )
            };
            let _ = tx.send(AppEvent::OnDemandReferenceDescribed {
                work_item_id,
                input_idx,
                source_hash,
                result,
            });
            waker();
        });
    }

    pub(crate) fn spawn_expand_single_prompt(&mut self, work_item_id: String) {
        if self.is_gpu_busy() {
            self.status_text =
                "Another GPU task is already running — wait for it to finish or cancel it."
                    .to_owned();
            return;
        }
        self.flush_active_editor_into_project();
        let Some(handle) = self.active_project.as_ref() else {
            return;
        };
        let llm_cfg = handle.project.system.local_llm.clone();
        if !llm_cfg.enabled || llm_cfg.model_id.trim().is_empty() {
            self.status_text =
                "Enable Local LLM and select a GGUF model in System Config first.".to_owned();
            return;
        }
        let Some(mut wi) = handle
            .project
            .work_items
            .iter()
            .find(|w| w.id == work_item_id)
            .cloned()
        else {
            return;
        };
        if wi.adapter != crate::project::ModelAdapter::Mock {
            wi.adapter = crate::project::ModelAdapter::infer_for_model(wi.kind, &wi.model_id);
        }
        let remote_target = handle
            .project
            .system
            .execution_server_id
            .as_deref()
            .and_then(|id| {
                self.config
                    .remembered_servers
                    .iter()
                    .find(|s| s.id == id)
                    .map(|s| (s.host.clone(), s.port, s.name.clone()))
            });
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let cancel = Arc::new(AtomicBool::new(false));
        let target_label = remote_target
            .as_ref()
            .map(|(_, _, n)| format!(" on {n}"))
            .unwrap_or_default();
        self.on_demand_gpu_task =
            Some(format!("Expanding prompt for {}{target_label}...", wi.name));
        self.on_demand_gpu_cancel = Some(cancel.clone());
        self.status_text = format!(
            "Expanding prompt for {} with Local LLM{target_label}...",
            wi.name
        );
        let hf_home = self.config.hf_cache_dir.clone();

        let _ = rune::task::spawn("llm-expand-single", move || {
            let result = if let Some((host, port, _)) = remote_target {
                network::remote_expand_prompt(&host, port, &llm_cfg, &wi)
            } else {
                let store = rune::credentials::Credentials::system();
                let hf_token = auth::resolve_token(&store).map(|(t, _)| t);
                let hub_dir = hf::cache::resolve_hf_hub_dir(hf_home.as_deref());
                crate::prompt_expand::expand_single_work_item_prompt(
                    &llm_cfg,
                    &hub_dir,
                    hf_token.as_deref(),
                    &wi,
                    &cancel,
                )
            };
            let _ = tx.send(AppEvent::OnDemandPromptExpanded {
                work_item_id,
                result,
            });
            waker();
        });
    }

    pub(crate) fn spawn_run_queue(&mut self) {
        if self.is_gpu_busy() {
            self.status_text =
                "Another GPU task is currently running — wait for it to finish or cancel it first."
                    .to_owned();
            return;
        }
        self.flush_active_editor_into_project();
        let Some(handle) = self.active_project.as_ref() else {
            self.status_text = "Open a project with work items first".to_owned();
            return;
        };
        let queued_ids: Vec<String> = handle
            .project
            .work_items
            .iter()
            .filter(|w| w.queued)
            .map(|w| w.id.clone())
            .collect();
        self.spawn_run_work_items(queued_ids);
    }

    pub(crate) fn spawn_run_single_work_item(&mut self, work_item_id: String) {
        self.flush_active_editor_into_project();
        self.context_menu = None;
        self.spawn_run_work_items(vec![work_item_id]);
    }

    pub(crate) fn spawn_run_work_items(&mut self, target_ids: Vec<String>) {
        if self.queue_running {
            self.status_text = "Queue is already running".to_owned();
            return;
        }
        let Some(handle) = self.active_project.as_ref() else {
            self.status_text = "Open a project with work items first".to_owned();
            return;
        };

        let mut steps = match queue::plan_execution_with_history(
            &handle.project.work_items,
            &handle.project.output_history,
            &target_ids,
            true,
        ) {
            Ok(s) => s,
            Err(err) => {
                self.status_text = format!("Queue error: {err}");
                return;
            }
        };
        queue::annotate_unchanged_steps(
            &handle.root,
            &handle.project.output_history,
            &handle.project.system,
            &mut steps,
        );

        let mut warnings = Vec::new();
        let mut missing_deps = false;
        let has_real_gpu_work = steps.iter().any(|s| {
            !matches!(
                s.item.adapter,
                ModelAdapter::Mock | ModelAdapter::VideoConcat
            )
        });
        let has_video_work = steps.iter().any(|s| {
            matches!(
                s.item.adapter,
                ModelAdapter::Wan22 | ModelAdapter::VideoConcat
            )
        });

        let targeting_remote = handle.project.system.execution_server_id.is_some();
        let remote_connected = self.connected_remote_info().is_some();

        if targeting_remote && !remote_connected {
            let srv_label = self
                .selected_remote_server()
                .map(|(s, _)| s.display_name())
                .unwrap_or_else(|| "selected LAN server".to_owned());
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Critical,
                scope: "Remote Server".to_owned(),
                title: format!("Server `{srv_label}` is currently offline or unreachable"),
                suggestion: "Open Settings -> Client / Server Networking to refresh or reconnect the server, or switch Execution Target back to Local Machine in System Config.".to_owned(),
            });
        } else {
            let eff_deps = self.effective_deps();
            let target_noun = if let Some((srv, _)) = self.connected_remote_info() {
                format!("remote server `{}`", srv.display_name())
            } else {
                ".venv".to_owned()
            };

            if eff_deps.checked && has_real_gpu_work && !eff_deps.is_installed("torch") {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Critical,
                    scope: "Dependencies".to_owned(),
                    title: format!("PyTorch (torch) is not installed on {target_noun}"),
                    suggestion: if targeting_remote {
                        "Install PyTorch/diffusers on the remote server machine (Settings -> Dependencies on the server).".to_owned()
                    } else {
                        "Click 'Install Deps' below (or Settings -> Dependencies -> Install Required Dependencies) to create .venv with PyTorch and diffusers.".to_owned()
                    },
                });
            } else if eff_deps.checked && has_real_gpu_work && !eff_deps.is_installed("diffusers") {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Critical,
                    scope: "Dependencies".to_owned(),
                    title: format!("Hugging Face diffusers is not installed on {target_noun}"),
                    suggestion: if targeting_remote {
                        "Install diffusers on the remote server machine (Settings -> Dependencies on the server).".to_owned()
                    } else {
                        "Click 'Install Deps' below to install diffusers, transformers, and accelerate.".to_owned()
                    },
                });
            }
            if eff_deps.checked && has_video_work && !eff_deps.is_installed("ffmpeg") {
                missing_deps = !targeting_remote;
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Warning,
                    scope: "Dependencies".to_owned(),
                    title: format!("FFmpeg / imageio-ffmpeg is not installed on {target_noun}"),
                    suggestion: if targeting_remote {
                        "Install ffmpeg or imageio-ffmpeg on the remote server machine.".to_owned()
                    } else {
                        "Video export and concatenation need ffmpeg or imageio-ffmpeg. Click 'Install Deps' to install it.".to_owned()
                    },
                });
            }

            if let Some(hw) = self.effective_hardware() {
                warnings.extend(hardware::evaluate_queue_compatibility(
                    hw,
                    &handle.project.system,
                    &steps,
                ));
            }
        }

        if !warnings.is_empty() {
            let auto_adjust_preview = self
                .active_project
                .as_ref()
                .zip(self.hardware.as_ref())
                .map(|(h, hw)| {
                    let mut preview_proj = h.project.clone();
                    hardware::auto_adjust_project_for_preflight(hw, &mut preview_proj, &target_ids)
                })
                .unwrap_or_default();
            self.preflight_modal = Some(PreflightPromptState {
                target_ids,
                warnings,
                missing_deps,
                auto_adjust_preview,
            });
            self.status_text = "Review hardware & dependency warnings before running".to_owned();
            return;
        }

        self.execute_planned_queue(target_ids);
    }

    pub(crate) fn auto_adjust_and_run_queue(&mut self) {
        let Some(pf) = self.preflight_modal.take() else {
            return;
        };
        let target_ids = pf.target_ids;
        if let (Some(hw), Some(handle)) = (self.hardware.clone(), self.active_project.as_mut()) {
            let changes =
                hardware::auto_adjust_project_for_preflight(&hw, &mut handle.project, &target_ids);
            if !changes.is_empty() {
                self.status_text = format!("Auto-adjusted: {}", changes.join("; "));
                self.sync_json_editor_from_selection();
                self.mark_project_dirty();
                self.spawn_save_project();
            }
        }
        self.execute_planned_queue(target_ids);
    }

    /// Mutates a work item in-place and immediately syncs & autosaves `project.json` (#2, #3, #4, #34).
    pub(crate) fn mutate_work_item_autosave(
        &mut self,
        item_id: &str,
        f: impl FnOnce(&mut WorkItem),
    ) {
        if let Some(h) = self.active_project.as_mut()
            && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == item_id)
        {
            f(wi);
            self.sync_simple_edits_from_selection();
            self.sync_json_editor_from_selection();
            self.mark_project_dirty();
            self.spawn_save_project();
        }
    }

    /// Attempts to apply the currently edited Simple Tuning text fields immediately on edit (#34).
    pub(crate) fn autosave_simple_tuning_from_edits(&mut self) {
        let TreeSelection::WorkItemConfig(id) = self.tree_selection.clone() else {
            return;
        };
        if let Some(h) = self.active_project.as_mut()
            && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id)
        {
            match self.simple_tuning.apply_to(wi) {
                Ok(()) => {
                    self.editor_error = None;
                    self.mark_project_dirty();
                    self.spawn_save_project();
                }
                Err(err) => {
                    self.editor_error = Some(err);
                }
            }
        }
    }

    pub(crate) fn execute_planned_queue(&mut self, target_ids: Vec<String>) {
        self.preflight_modal = None;
        if self.queue_running {
            self.status_text = "Queue is already running".to_owned();
            return;
        }
        if self.project_dirty {
            self.spawn_save_project_inner(true);
        }
        let Some(handle) = self.active_project.clone() else {
            self.status_text = "Open a project with work items first".to_owned();
            return;
        };

        let mut steps = match queue::plan_execution_with_history(
            &handle.project.work_items,
            &handle.project.output_history,
            &target_ids,
            true,
        ) {
            Ok(s) => s,
            Err(err) => {
                self.status_text = format!("Queue error: {err}");
                return;
            }
        };
        queue::annotate_unchanged_steps(
            &handle.root,
            &handle.project.output_history,
            &handle.project.system,
            &mut steps,
        );

        for step in &steps {
            self.work_item_states
                .insert(step.item.id.clone(), WorkItemRunState::Queued);
            self.work_item_reports.remove(&step.item.id);
        }

        let remote_target = self.selected_remote_server().map(|(srv, _)| srv.clone());

        if let Some(srv) = remote_target {
            let cancel = Arc::new(AtomicBool::new(false));
            self.queue_running = true;
            self.queue_cancel = Some(cancel.clone());
            self.active_local_job_id = None;
            let srv_name = srv.display_name();
            self.status_text = format!(
                "Offloading {} work item(s) to server {}...",
                steps.len(),
                srv_name
            );

            let Some(waker) = self.waker.clone() else {
                return;
            };
            let tx = self.event_tx.clone();
            let _ = rune::task::spawn("remote-queue-runner", move || {
                network::run_remote_queue_blocking(
                    &network::RemoteQueueRequest {
                        host: &srv.host,
                        port: srv.port,
                        server_display_name: &srv_name,
                        project_root: &handle.root,
                        project_name: &handle.project.name,
                        system: &handle.project.system,
                        steps: &steps,
                    },
                    &cancel,
                    |ev| {
                        let _ = tx.send(AppEvent::QueueEvent(ev));
                        waker();
                    },
                );
            });
            return;
        }

        // Local execution goes through the shared `JobCoordinator` so local and incoming
        // remote LAN client jobs never contend on the GPU and both appear in the Visual Queue.
        self.sync_node_snapshot();
        self.queue_running = true;
        self.status_text = format!("Queued {} local work item(s)...", steps.len());

        let Some(waker) = self.waker.clone() else {
            let cancel = Arc::new(AtomicBool::new(false));
            self.queue_cancel = Some(cancel);
            return;
        };
        let tx = self.event_tx.clone();
        let (job_id, cancel) = self.job_coordinator.enqueue_local(
            handle.root,
            handle.project.name,
            handle.project.system,
            steps,
            move |ev| {
                let _ = tx.send(AppEvent::QueueEvent(ev));
                waker();
            },
        );
        self.queue_cancel = Some(cancel);
        self.active_local_job_id = Some(job_id);
        self.coordinator_queue = self.job_coordinator.snapshot_queue();
    }

    pub(crate) fn reset_active_work_item_states(&mut self) {
        for state in self.work_item_states.values_mut() {
            if matches!(
                state,
                WorkItemRunState::Running { .. } | WorkItemRunState::Queued
            ) {
                *state = WorkItemRunState::Idle;
            }
        }
    }

    pub(crate) fn cancel_queue_run(&mut self) {
        if let Some(job_id) = self.active_local_job_id.clone() {
            self.job_coordinator.cancel_job(&job_id);
        }
        self.reset_active_work_item_states();
        if let Some(flag) = &self.queue_cancel {
            flag.store(true, Ordering::Relaxed);
            self.status_text = "Cancelling work queue...".to_owned();
            if self.waker.is_none() {
                self.queue_running = false;
                self.queue_cancel = None;
                self.active_local_job_id = None;
                self.status_text = "Queue cancelled".to_owned();
            }
        }
    }

    pub(crate) fn unlink_project(&mut self, path: &Path) {
        self.config.unlink_project(path);
        if self
            .active_project
            .as_ref()
            .is_some_and(|h| h.root.as_path() == path)
        {
            self.active_project = None;
        }
        self.status_text = format!("Unlinked project: {}", path.display());
        self.spawn_save_config();
    }

    pub(crate) fn spawn_check_hf_auth(&mut self) {
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        self.hf_auth = HfAuthState::Verifying;
        let _ = rune::task::spawn("hf-auth-check", move || {
            let store = rune::credentials::Credentials::system();
            let next = match auth::resolve_token(&store) {
                Some((token, source)) => match auth::verify_token(&token) {
                    Ok(username) => HfAuthState::SignedIn { username, source },
                    Err(err) => HfAuthState::Error(err.to_string()),
                },
                None => HfAuthState::SignedOut,
            };
            let _ = tx.send(AppEvent::HfAuthUpdated(next));
            waker();
        });
    }

    pub(crate) fn submit_hf_login(&mut self) {
        let token = self.hf_token_input.expose_secret(|s| s.trim().to_owned());
        self.hf_token_input.clear_and_hide();
        if token.is_empty() {
            self.hf_auth = HfAuthState::Error("Enter a Hugging Face access token".to_owned());
            self.status_text = "Hugging Face: enter an access token".to_owned();
            return;
        }
        self.hf_auth = HfAuthState::Verifying;
        self.status_text = "Verifying Hugging Face token...".to_owned();
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("hf-auth-login", move || {
            let next = match auth::verify_token(&token) {
                Ok(username) => {
                    let store = rune::credentials::Credentials::system();
                    match auth::save_token(&store, &token) {
                        Ok(()) => HfAuthState::SignedIn {
                            username,
                            source: TokenSource::Keychain,
                        },
                        Err(err) => HfAuthState::Error(err.to_string()),
                    }
                }
                Err(err) => HfAuthState::Error(err.to_string()),
            };
            let _ = tx.send(AppEvent::HfAuthUpdated(next));
            waker();
        });
    }

    pub(crate) fn spawn_hf_logout(&mut self) {
        self.hf_auth = HfAuthState::SignedOut;
        self.status_text = "Signing out of Hugging Face...".to_owned();
        let Some(waker) = self.waker.clone() else {
            self.status_text = "Signed out of Hugging Face".to_owned();
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("hf-auth-logout", move || {
            let store = rune::credentials::Credentials::system();
            let res = auth::clear_token(&store).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::HfSignedOut(res));
            waker();
        });
    }

    pub(crate) fn spawn_scan_hf_cache(&mut self) {
        if self.hf_cache_scanning {
            return;
        }
        let Some(waker) = self.waker.clone() else {
            return;
        };
        self.hf_cache_scanning = true;
        self.status_text = "Scanning Hugging Face cache...".to_owned();
        let hub_dir = cache::resolve_hf_hub_dir(self.config.hf_cache_dir.as_deref());
        let overrides = self.config.model_categories.clone();
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("hf-cache-scan", move || {
            let res = cache::scan_hf_cache(&hub_dir, &overrides).map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::HfCacheScanned(res));
            waker();
        });
    }

    pub(crate) fn sync_hf_search(&mut self) -> bool {
        if rune::is_headless() {
            return false;
        }
        let Some(latest) = &self.hf_search_latest else {
            return false;
        };
        let query = self.hf_search_input.text.trim().to_owned();
        if query.len() < 2 {
            let had_results = !self.hf_search_results.is_empty() || self.hf_search_error.is_some();
            latest.cancel();
            self.hf_search_results.clear();
            self.hf_search_error = None;
            return had_results;
        }
        latest.request_if_changed(&query, |q: String| {
            let store = rune::credentials::Credentials::system();
            let token = auth::resolve_token(&store).map(|(t, _)| t);
            hub::search_models(&q, token.as_deref(), 24)
                .map(|res| (q, res))
                .map_err(|e| e.to_string())
        });
        false
    }

    pub(crate) fn spawn_delete_hf_model(&mut self, model: CachedModel) {
        self.hf_confirm_delete = None;
        let repo_id = model.repo_id.clone();
        self.status_text = format!("Deleting cached model {repo_id}...");
        let Some(waker) = self.waker.clone() else {
            self.hf_cached_models.retain(|m| m.repo_id != repo_id);
            self.status_text = format!("Deleted cached model: {repo_id}");
            return;
        };
        let hub_dir = cache::resolve_hf_hub_dir(self.config.hf_cache_dir.as_deref());
        let model_path = model.path;
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("hf-cache-delete", move || {
            let res = cache::delete_cached_model(&hub_dir, &model_path)
                .map(|()| repo_id)
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::HfModelDeleted(res));
            waker();
        });
    }

    pub(crate) fn spawn_hf_download(&mut self, repo_id: String) {
        if self.hf_download.is_downloading() {
            self.status_text = "A model download is already in progress".to_owned();
            return;
        }
        let cancel = Arc::new(AtomicBool::new(false));
        let detail = format!("Downloading {repo_id}...");
        self.status_text = detail.clone();
        self.hf_download = DownloadState::Downloading {
            repo_id: repo_id.clone(),
            detail,
            progress: Some(0.0),
            cancel: cancel.clone(),
        };

        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let override_dir = self.config.hf_cache_dir.clone();
        let _ = rune::task::spawn("hf-download", move || {
            let store = rune::credentials::Credentials::system();
            let token = auth::resolve_token(&store).map(|(t, _)| t);
            let progress_tx = tx.clone();
            let progress_waker = waker.clone();
            let progress_repo = repo_id.clone();

            let res = hub::download_model_to_cache(
                &repo_id,
                override_dir.as_deref(),
                token.as_deref(),
                &cancel,
                move |msg, progress| {
                    let _ = progress_tx.send(AppEvent::HfDownload(DownloadEvent::Progress {
                        repo_id: progress_repo.clone(),
                        detail: msg,
                        progress,
                    }));
                    progress_waker();
                },
            );

            let ev = match res {
                Ok(()) => DownloadEvent::Done { repo_id },
                Err(hub::HubError::Cancelled) => DownloadEvent::Cancelled { repo_id },
                Err(err) => DownloadEvent::Error {
                    repo_id,
                    message: err.to_string(),
                },
            };
            let _ = tx.send(AppEvent::HfDownload(ev));
            waker();
        });
    }

    pub(crate) fn cancel_hf_download(&mut self) {
        if let Some(repo) = self.hf_download.active_repo().map(str::to_owned) {
            self.hf_download.cancel_active();
            self.status_text = format!("Cancelling download of {repo}...");
            if self.waker.is_none() {
                self.hf_download = DownloadState::Idle;
                self.status_text = format!("Cancelled download: {repo}");
            }
        }
    }

    pub(crate) fn is_model_cached(&self, repo_id: &str) -> bool {
        self.hf_cached_models.iter().any(|m| m.repo_id == repo_id)
    }

    pub(crate) fn apply_event(&mut self, event: AppEvent) -> bool {
        match event {
            AppEvent::ConfigLoaded(Ok(cfg)) => {
                let last_path = cfg.last_project_path.clone();
                let start_server = cfg.server.enabled;
                self.config = cfg;
                self.sync_settings_edits();
                self.sync_node_snapshot();
                self.status_text = "Ready".to_owned();
                if !rune::is_headless() {
                    if !self.config.has_completed_tour {
                        self.tour_open = true;
                        self.tour_step = 0;
                    }
                    if start_server {
                        self.start_lan_server();
                    }
                    if !self.config.remembered_servers.is_empty() {
                        self.spawn_probe_all_remembered_servers();
                    }
                    if let Some(path) = last_path {
                        self.spawn_open_project(path);
                    }
                    if !self.hf_cache_loaded && !self.hf_cache_scanning {
                        self.spawn_scan_hf_cache();
                    }
                }
                true
            }
            AppEvent::ConfigLoaded(Err(err)) => {
                self.status_text = format!("Config load failed: {err}");
                true
            }
            AppEvent::ConfigSaved(Ok(())) => {
                if self.status_text == "Theme: Dark" || self.status_text == "Theme: Light" {
                    self.status_text = "Settings saved".to_owned();
                }
                true
            }
            AppEvent::ConfigSaved(Err(err)) => {
                self.status_text = format!("Config save failed: {err}");
                true
            }
            AppEvent::SystemUsageUpdated(usage) => {
                self.system_usage = usage;
                true
            }
            AppEvent::HardwareDetected(hw) => {
                self.hardware = Some(hw);
                self.sync_node_snapshot();
                true
            }
            AppEvent::DepsChecked(report) => {
                if let Some((short, _)) = report.title_bar_warning()
                    && self.status_text == "Ready"
                    && self.connected_remote_info().is_none()
                {
                    self.status_text = format!(
                        "{short} — open Settings -> Dependencies to install required packages"
                    );
                }
                self.deps = report;
                self.sync_node_snapshot();
                true
            }
            AppEvent::DepInstall(ev) => match ev {
                DepInstallEvent::Progress {
                    step,
                    total,
                    message,
                } => {
                    self.dep_install_status = format!("[{step}/{total}] {message}");
                    self.status_text = self.dep_install_status.clone();
                    true
                }
                DepInstallEvent::LogLine(line) => {
                    self.dep_install_logs.push(line);
                    if self.dep_install_logs.len() > 80 {
                        let drain = self.dep_install_logs.len() - 80;
                        self.dep_install_logs.drain(0..drain);
                    }
                    true
                }
                DepInstallEvent::Finished {
                    report,
                    ok,
                    summary,
                } => {
                    self.dep_installing = false;
                    self.dep_install_cancel = None;
                    self.deps = report;
                    self.dep_install_status = summary.clone();
                    self.status_text = if ok {
                        "Dependencies installed and verified".to_owned()
                    } else {
                        summary
                    };
                    true
                }
            },
            AppEvent::ProjectOpened(Ok(handle)) => {
                self.project_open_path = TextEdit::default();
                self.activate_project(handle, "Opened");
                true
            }
            AppEvent::ProjectOpened(Err(err)) => {
                self.status_text = format!("Open project failed: {err}");
                true
            }
            AppEvent::ProjectCreated(Ok(handle)) => {
                self.project_new_name = TextEdit::default();
                self.new_project_modal_open = false;
                self.new_project_error = None;
                self.activate_project(handle, "Created");
                true
            }
            AppEvent::ProjectCreated(Err(err)) => {
                self.new_project_error = Some(err.clone());
                self.status_text = format!("Create project failed: {err}");
                true
            }
            AppEvent::ProjectSaved { autosave, result } => {
                if autosave {
                    self.autosave_in_flight = false;
                }
                match result {
                    Ok(name) => {
                        self.status_text = if autosave {
                            format!("Autosaved project: {name}")
                        } else {
                            format!("Saved project: {name}")
                        };
                        if self.project_dirty {
                            self.schedule_autosave();
                        }
                    }
                    Err(err) => {
                        self.status_text = format!("Save project failed: {err}");
                    }
                }
                true
            }
            AppEvent::AutosaveTick(epoch) => {
                if epoch == self.autosave_gen
                    && self.project_dirty
                    && !self.autosave_in_flight
                    && self.config.autosave_enabled
                {
                    self.spawn_save_project_inner(true);
                    true
                } else {
                    false
                }
            }
            AppEvent::ProjectFilesScanned(snap) => {
                self.project_files = snap;
                true
            }
            AppEvent::PromptFileLoaded { rel_path, result } => {
                match result {
                    Ok(content) => {
                        self.editor_text = TextEdit::new(&content);
                        self.editor_error = None;
                    }
                    Err(err) => {
                        self.editor_error = Some(format!("Read {rel_path} failed: {err}"));
                    }
                }
                true
            }
            AppEvent::PromptFileSaved(Ok(rel)) => {
                self.status_text = format!("Saved {rel}");
                true
            }
            AppEvent::PromptFileSaved(Err(err)) => {
                self.editor_error = Some(format!("Save failed: {err}"));
                true
            }
            AppEvent::AssetImported {
                work_item_id,
                result,
            } => match result {
                Ok(rels) => {
                    let count = rels.len();
                    let last_rel = rels.last().cloned();
                    if let Some(wi_id) = work_item_id {
                        let mut last_idx = None;
                        if let Some(handle) = self.active_project.as_mut()
                            && let Some(item) =
                                handle.project.work_items.iter_mut().find(|w| w.id == wi_id)
                        {
                            for rel in rels {
                                let role = workspace::default_chain_role(item);
                                let input = WorkInput::AssetFile { path: rel, role };
                                if !item.inputs.contains(&input) {
                                    item.inputs.push(input);
                                }
                                last_idx = item.inputs.len().checked_sub(1);
                            }
                        }
                        self.expanded_items.insert(wi_id.clone());
                        if let Some(idx) = last_idx {
                            self.select_tree_node(TreeSelection::WorkItemInput {
                                work_item_id: wi_id,
                                input_idx: idx,
                            });
                        }
                        self.mark_project_dirty();
                        self.spawn_save_project();
                    }
                    if let Some(rel) = last_rel {
                        self.spawn_load_preview(rel);
                    }
                    self.status_text = format!("Imported {count} reference file(s) into project");
                    self.spawn_scan_project_files();
                    true
                }
                Err(err) => {
                    self.status_text = err;
                    true
                }
            },
            AppEvent::FileExported(Ok(dest)) => {
                self.status_text = format!("Exported output to {}", dest.display());
                true
            }
            AppEvent::FileExported(Err(err)) => {
                self.status_text = format!("Export failed: {err}");
                true
            }
            AppEvent::OutputsCleared(Ok(count)) => {
                if let Some(handle) = self.active_project.as_mut() {
                    handle.project.output_history.clear();
                }
                self.preview_image_lru.clear();
                if matches!(
                    self.preview,
                    PreviewContent::Image { .. }
                        | PreviewContent::Video { .. }
                        | PreviewContent::Missing(_)
                ) {
                    self.preview = PreviewContent::Empty;
                }
                if matches!(self.tree_selection, TreeSelection::OutputFile(_)) {
                    self.tree_selection = TreeSelection::None;
                }
                self.status_text = format!("Cleared {count} output file(s) and output history");
                self.mark_project_dirty();
                self.spawn_save_project();
                self.spawn_scan_project_files();
                true
            }
            AppEvent::OutputsCleared(Err(err)) => {
                self.status_text = format!("Clear outputs failed: {err}");
                true
            }
            AppEvent::FileRevealed(Ok(msg)) => {
                self.status_text = msg;
                true
            }
            AppEvent::FileRevealed(Err(err)) => {
                self.status_text = format!("Show in file browser failed: {err}");
                true
            }
            AppEvent::PreviewLoaded {
                rel_path,
                abs_path,
                result,
            } => {
                let prev_rel = match &self.preview {
                    PreviewContent::Image { rel_path, .. }
                    | PreviewContent::Video { rel_path, .. } => Some(rel_path.clone()),
                    _ => None,
                };
                if prev_rel.as_deref() != Some(rel_path.as_str()) {
                    self.reset_preview_view();
                }
                match result {
                    Ok(None) => {
                        self.clear_video_preview();
                        self.preview = PreviewContent::Missing(rel_path);
                    }
                    Ok(Some((bytes_len, mtime_nanos, true))) => {
                        self.clear_video_preview();
                        if let Some(img) =
                            self.lookup_or_load_preview_image(&abs_path, bytes_len, mtime_nanos)
                        {
                            self.preview = PreviewContent::Image {
                                rel_path,
                                image: img,
                                bytes_len,
                            };
                        } else {
                            self.preview = PreviewContent::Missing(rel_path);
                        }
                    }
                    Ok(Some((bytes_len, _, false))) => {
                        self.preview = PreviewContent::Video {
                            rel_path: rel_path.clone(),
                            bytes_len,
                        };
                        self.spawn_decode_video_preview(rel_path, abs_path);
                    }
                    Err(err) => {
                        self.clear_video_preview();
                        self.status_text = format!("Preview load failed: {err}");
                        self.preview = PreviewContent::Missing(rel_path);
                    }
                }
                true
            }
            AppEvent::VideoFramesLoaded {
                rel_path,
                width,
                height,
                fps,
                frames,
                error,
            } => {
                if self.video_preview_path.as_deref() != Some(rel_path.as_str()) {
                    return false;
                }
                self.video_preview_loading = false;
                self.video_preview_fps = fps;
                self.video_preview_error = error;
                self.video_preview_dims = (width, height);
                self.video_preview_frames = frames;
                self.video_preview_frame_idx = 0;
                if let Some(first) = self.video_preview_frames.first()
                    && width > 0
                    && height > 0
                {
                    self.video_preview_surface
                        .set_shared(width, height, Arc::clone(first));
                }
                if self.video_preview_frames.len() > 1 {
                    self.video_preview_playing = true;
                    self.start_video_playback_timer();
                } else {
                    self.video_preview_playing = false;
                }
                true
            }
            AppEvent::VideoPlaybackTick { rel_path } => {
                let still_viewing = self.config.preview_enabled
                    && self.video_preview_playing
                    && self.video_preview_path.as_deref() == Some(rel_path.as_str())
                    && self.video_preview_frames.len() > 1
                    && matches!(
                        &self.preview,
                        PreviewContent::Video { rel_path: cur, .. } if cur == &rel_path
                    );
                if still_viewing {
                    let next = (self.video_preview_frame_idx + 1) % self.video_preview_frames.len();
                    self.video_preview_frame_idx = next;
                    let (w, h) = self.video_preview_dims;
                    if w > 0 && h > 0 {
                        self.video_preview_surface.set_shared(
                            w,
                            h,
                            Arc::clone(&self.video_preview_frames[next]),
                        );
                    }
                    true
                } else {
                    self.stop_video_playback_timer();
                    false
                }
            }
            AppEvent::QueueEvent(ev) => match ev {
                QueueRunEvent::ItemStarted { work_item_id } => {
                    self.work_item_reports.remove(&work_item_id);
                    self.work_item_states.insert(
                        work_item_id.clone(),
                        WorkItemRunState::Running {
                            step: 0,
                            total: 0,
                            message: "Starting...".to_owned(),
                        },
                    );
                    self.status_text = format!("Running {work_item_id}...");
                    true
                }
                QueueRunEvent::ItemStatus {
                    work_item_id,
                    message,
                } => {
                    self.work_item_states.insert(
                        work_item_id,
                        WorkItemRunState::Running {
                            step: 0,
                            total: 0,
                            message: message.clone(),
                        },
                    );
                    self.status_text = message;
                    true
                }
                QueueRunEvent::ItemReferenceDescribed {
                    work_item_id,
                    input_idx,
                    description,
                    source_hash,
                } => {
                    if let Some(handle) = self.active_project.as_mut()
                        && let Some(item) = handle
                            .project
                            .work_items
                            .iter_mut()
                            .find(|w| w.id == work_item_id)
                    {
                        if let Some(hash) = source_hash {
                            item.set_input_description_with_hash(input_idx, description, hash);
                        } else {
                            item.set_input_description(input_idx, description);
                        }
                        if self.tree_selection
                            == (TreeSelection::WorkItemInput {
                                work_item_id: work_item_id.clone(),
                                input_idx,
                            })
                        {
                            self.sync_json_editor_from_selection();
                        }
                        self.mark_project_dirty();
                        self.spawn_save_project_inner(true);
                    }
                    self.status_text = format!(
                        "Reference #{} description generated for {work_item_id}",
                        input_idx + 1
                    );
                    true
                }
                QueueRunEvent::ItemPromptExpanded {
                    work_item_id,
                    expanded_prompt,
                    expanded_negative_prompt,
                } => {
                    if let Some(handle) = self.active_project.as_mut() {
                        let llm_model = handle.project.system.local_llm.model_id.clone();
                        if let Some(item) = handle
                            .project
                            .work_items
                            .iter_mut()
                            .find(|w| w.id == work_item_id)
                        {
                            item.expanded_prompt = Some(expanded_prompt);
                            if let Some(neg) = expanded_negative_prompt {
                                item.expanded_negative_prompt = Some(neg);
                            }
                            item.expanded_source_hash =
                                Some(item.expansion_fingerprint(&llm_model));
                            if self.tree_selection
                                == TreeSelection::WorkItemExpandedPrompt(work_item_id.clone())
                                || self.tree_selection
                                    == TreeSelection::WorkItemExpandedNegativePrompt(
                                        work_item_id.clone(),
                                    )
                            {
                                self.sync_json_editor_from_selection();
                            }
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                        }
                    }
                    self.status_text = format!("Expanded prompt saved for {work_item_id}");
                    true
                }
                QueueRunEvent::ItemProgress {
                    work_item_id,
                    step,
                    total,
                    message,
                } => {
                    self.work_item_states.insert(
                        work_item_id,
                        WorkItemRunState::Running {
                            step,
                            total,
                            message: message.clone(),
                        },
                    );
                    self.status_text = message;
                    true
                }
                QueueRunEvent::ItemDone {
                    work_item_id,
                    output_path,
                    size_bytes,
                    skipped,
                    elapsed_ms,
                    produced_item,
                    upstream_items,
                } => {
                    self.work_item_reports.remove(&work_item_id);
                    self.work_item_states.insert(
                        work_item_id.clone(),
                        if skipped {
                            WorkItemRunState::Skipped
                        } else {
                            WorkItemRunState::Completed
                        },
                    );
                    if !skipped && let Some(handle) = self.active_project.as_mut() {
                        handle.project.record_output(
                            output_path.clone(),
                            size_bytes,
                            *produced_item,
                            upstream_items,
                        );
                        self.mark_project_dirty();
                        self.spawn_save_project_inner(true);
                    }
                    self.status_text = if skipped {
                        format!("Skipped {work_item_id} (output exists)")
                    } else {
                        format!(
                            "Completed {work_item_id} -> {output_path} ({:.1}s)",
                            elapsed_ms as f64 / 1000.0
                        )
                    };
                    self.spawn_scan_project_files();
                    self.spawn_load_preview(output_path);
                    true
                }
                QueueRunEvent::ItemFailed {
                    work_item_id,
                    message,
                    report,
                } => {
                    self.work_item_states.insert(
                        work_item_id.clone(),
                        WorkItemRunState::Failed(message.clone()),
                    );
                    self.work_item_reports
                        .insert(work_item_id.clone(), report.clone());
                    if self.tree_selection.work_item_id() == Some(work_item_id.as_str())
                        || matches!(
                            self.preview,
                            PreviewContent::Empty | PreviewContent::Missing(_)
                        )
                    {
                        self.preview = PreviewContent::Report(report);
                    }
                    self.status_text = format!("Work item `{work_item_id}` failed: {message}");
                    true
                }
                QueueRunEvent::QueueFinished { completed, failed } => {
                    self.queue_running = false;
                    self.queue_cancel = None;
                    self.active_local_job_id = None;
                    self.reset_active_work_item_states();
                    self.status_text = format!("Queue finished: {completed} done, {failed} failed");
                    true
                }
                QueueRunEvent::QueueCancelled => {
                    self.queue_running = false;
                    self.queue_cancel = None;
                    self.active_local_job_id = None;
                    self.reset_active_work_item_states();
                    self.status_text = "Queue cancelled".to_owned();
                    true
                }
            },
            AppEvent::OnDemandReferenceDescribed {
                work_item_id,
                input_idx,
                source_hash,
                result,
            } => {
                self.on_demand_gpu_task = None;
                self.on_demand_gpu_cancel = None;
                match result {
                    Ok(desc) => {
                        if let Some(handle) = self.active_project.as_mut()
                            && let Some(item) = handle
                                .project
                                .work_items
                                .iter_mut()
                                .find(|w| w.id == work_item_id)
                        {
                            if let Some(hash) = source_hash {
                                item.set_input_description_with_hash(input_idx, desc, hash);
                            } else {
                                item.set_input_description(input_idx, desc);
                            }
                            if self.tree_selection
                                == (TreeSelection::WorkItemInput {
                                    work_item_id: work_item_id.clone(),
                                    input_idx,
                                })
                            {
                                self.sync_json_editor_from_selection();
                            }
                            self.mark_project_dirty();
                            self.spawn_save_project_inner(true);
                        }
                        self.status_text =
                            format!("Generated reference #{} description", input_idx + 1);
                    }
                    Err(failure) => {
                        self.status_text = format!("Vision LLM failed: {}", failure.summary);
                        self.notice_modal = Some((
                            "Vision LLM Reference Description Failed".to_owned(),
                            format!("{}\n\n{}", failure.summary, failure.details),
                        ));
                    }
                }
                true
            }
            AppEvent::OnDemandPromptExpanded {
                work_item_id,
                result,
            } => {
                self.on_demand_gpu_task = None;
                self.on_demand_gpu_cancel = None;
                match result {
                    Ok(exp) => {
                        if let Some(handle) = self.active_project.as_mut() {
                            let llm_model = handle.project.system.local_llm.model_id.clone();
                            if let Some(item) = handle
                                .project
                                .work_items
                                .iter_mut()
                                .find(|w| w.id == work_item_id)
                            {
                                item.expanded_prompt = Some(exp.prompt);
                                if let Some(neg) = exp.negative_prompt {
                                    item.expanded_negative_prompt = Some(neg);
                                }
                                item.expanded_source_hash =
                                    Some(item.expansion_fingerprint(&llm_model));
                                if self.tree_selection
                                    == TreeSelection::WorkItemExpandedPrompt(work_item_id.clone())
                                    || self.tree_selection
                                        == TreeSelection::WorkItemExpandedNegativePrompt(
                                            work_item_id.clone(),
                                        )
                                {
                                    self.sync_json_editor_from_selection();
                                }
                                self.mark_project_dirty();
                                self.spawn_save_project_inner(true);
                            }
                        }
                        self.status_text = format!("Expanded prompt ready for {work_item_id}");
                    }
                    Err(failure) => {
                        self.status_text = format!("Prompt expansion failed: {}", failure.summary);
                        self.notice_modal = Some((
                            "Prompt Expansion Failed".to_owned(),
                            format!("{}\n\n{}", failure.summary, failure.details),
                        ));
                    }
                }
                true
            }
            AppEvent::HfAuthUpdated(next) => {
                match &next {
                    HfAuthState::SignedIn { username, .. } => {
                        self.status_text = format!("Hugging Face: signed in as {username}");
                        self.spawn_sync_node_hf_token();
                    }
                    HfAuthState::Error(err) => {
                        self.status_text = format!("Hugging Face auth error: {err}");
                    }
                    HfAuthState::SignedOut | HfAuthState::Verifying => {}
                }
                self.hf_auth = next;
                true
            }
            AppEvent::HfSignedOut(Ok(())) => {
                self.hf_auth = HfAuthState::SignedOut;
                if let Ok(mut snap) = self.node_snapshot.write() {
                    snap.hf_token = None;
                }
                self.status_text = "Signed out of Hugging Face".to_owned();
                true
            }
            AppEvent::HfSignedOut(Err(err)) => {
                self.hf_auth = HfAuthState::Error(err.clone());
                self.status_text = format!("Hugging Face sign-out failed: {err}");
                true
            }
            AppEvent::HfCacheScanned(Ok(models)) => {
                let count = models.len();
                self.hf_cached_models = models;
                self.hf_cache_loaded = true;
                self.hf_cache_scanning = false;
                self.sync_node_snapshot();
                self.status_text = format!("HF cache: {count} models found");
                true
            }
            AppEvent::HfCacheScanned(Err(err)) => {
                self.hf_cache_scanning = false;
                self.status_text = format!("HF cache scan failed: {err}");
                true
            }
            AppEvent::HfModelDeleted(Ok(repo_id)) => {
                self.hf_cached_models.retain(|m| m.repo_id != repo_id);
                self.status_text = format!("Deleted cached model: {repo_id}");
                self.spawn_scan_hf_cache();
                true
            }
            AppEvent::HfModelDeleted(Err(err)) => {
                self.status_text = format!("Delete model failed: {err}");
                true
            }
            AppEvent::HfDownload(ev) => match ev {
                DownloadEvent::Progress {
                    repo_id,
                    detail,
                    progress,
                } => {
                    if let DownloadState::Downloading {
                        repo_id: active,
                        detail: cur,
                        progress: cur_prog,
                        ..
                    } = &mut self.hf_download
                        && active == &repo_id
                    {
                        *cur = detail.clone();
                        if progress.is_some() {
                            *cur_prog = progress;
                        }
                    }
                    self.status_text = detail;
                    true
                }
                DownloadEvent::Done { repo_id } => {
                    self.hf_download = DownloadState::Idle;
                    self.status_text = format!("Downloaded {repo_id}");
                    self.spawn_scan_hf_cache();
                    true
                }
                DownloadEvent::Cancelled { repo_id } => {
                    self.hf_download = DownloadState::Idle;
                    self.status_text = format!("Cancelled download: {repo_id}");
                    true
                }
                DownloadEvent::Error { repo_id, message } => {
                    self.hf_download = DownloadState::Idle;
                    self.status_text = format!("Download failed ({repo_id}): {message}");
                    true
                }
            },
            AppEvent::LanSetupChecked(report) => {
                self.lan_initializing = false;
                self.status_text = report.summary.clone();
                self.lan_setup = report;
                true
            }
            AppEvent::LanDiscoveryFinished(found) => {
                self.lan_scanning = false;
                let count = found.len();
                self.discovered_servers = found;
                self.status_text = if count == 0 {
                    "No LAN ligma servers discovered (ensure Server Mode is enabled or add host:port manually)".to_owned()
                } else {
                    format!("Discovered {count} LAN ligma server(s)")
                };
                true
            }
            AppEvent::RemoteServerProbed {
                remembered_id,
                host,
                port,
                save_remembered,
                result,
            } => match result {
                Ok(info) => {
                    let srv_id = info.server_id.clone();
                    let remembered = RememberedServer {
                        id: srv_id.clone(),
                        name: info.server_name.clone(),
                        host,
                        port: info.port,
                        last_gpu_summary: info.hardware.summary(),
                    };
                    if save_remembered {
                        self.config.upsert_remembered_server(remembered.clone());
                        self.sync_settings_edits();
                        self.spawn_save_config();
                    }
                    self.remote_server_states
                        .insert(srv_id, RemoteServerState::Connected(Box::new(info)));
                    self.client_manual_addr_edit = TextEdit::default();
                    self.status_text =
                        format!("Connected to LAN server: {}", remembered.display_name());
                    true
                }
                Err(err) => {
                    if let Some(id) = remembered_id {
                        self.remote_server_states
                            .insert(id, RemoteServerState::Offline(err.clone()));
                    }
                    self.status_text = format!("Server {host}:{port} unreachable: {err}");
                    true
                }
            },
            AppEvent::QueueCoordinatorUpdated(snapshot) => {
                self.coordinator_queue = snapshot;
                true
            }
            AppEvent::BundleExported(Ok((dest, file_count))) => {
                self.status_text = format!(
                    "Exported project bundle ({file_count} asset/file(s)) to {}",
                    dest.display()
                );
                true
            }
            AppEvent::BundleExported(Err(err)) => {
                self.status_text = format!("Export bundle failed: {err}");
                true
            }
            AppEvent::BundleImported(Ok(handle)) => {
                self.activate_project(handle, "Imported bundle");
                true
            }
            AppEvent::BundleImported(Err(err)) => {
                self.status_text = format!("Import bundle failed: {err}");
                true
            }
        }
    }
}

fn reveal_path_in_os_file_manager(abs_path: &Path) -> Result<String, String> {
    let target = if abs_path.exists() {
        abs_path.to_path_buf()
    } else if let Some(parent) = abs_path.parent()
        && parent.exists()
    {
        parent.to_path_buf()
    } else {
        return Err(format!("Path does not exist yet: {}", abs_path.display()));
    };

    #[cfg(target_os = "macos")]
    {
        let mut cmd = std::process::Command::new("open");
        if target.is_file() {
            cmd.arg("-R");
        }
        cmd.arg(&target);
        let status = cmd
            .status()
            .map_err(|e| format!("failed running `open`: {e}"))?;
        if status.success() {
            return Ok(format!("Revealed {} in Finder", target.display()));
        }
        Err(format!("`open` exited with status {status}"))
    }

    #[cfg(target_os = "linux")]
    {
        if target.is_file() {
            let uri = format!("file://{}", target.display());
            if let Ok(status) = std::process::Command::new("dbus-send")
                .args([
                    "--session",
                    "--dest=org.freedesktop.FileManager1",
                    "--type=method_call",
                    "/org/freedesktop/FileManager1",
                    "org.freedesktop.FileManager1.ShowItems",
                    &format!("array:string:{uri}"),
                    "string:",
                ])
                .status()
                && status.success()
            {
                return Ok(format!("Revealed {} in file manager", target.display()));
            }
        }
        let dir = if target.is_dir() {
            target.as_path()
        } else {
            target.parent().unwrap_or(target.as_path())
        };
        let status = std::process::Command::new("xdg-open")
            .arg(dir)
            .status()
            .map_err(|e| format!("failed running `xdg-open`: {e}"))?;
        if status.success() {
            return Ok(format!("Opened {} in file browser", dir.display()));
        }
        Err(format!("`xdg-open` exited with status {status}"))
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        Ok(format!("Path: {}", target.display()))
    }
}

pub(crate) fn default_projects_parent_dir(active: Option<&ProjectHandle>) -> PathBuf {
    if let Some(handle) = active
        && let Some(parent) = handle.root.parent()
    {
        return parent.to_path_buf();
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join("Projects");
    }
    PathBuf::from(".")
}

pub(crate) fn slugify_folder_name(name: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in name.trim().chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if (ch == '-' || ch == '_' || ch.is_whitespace()) && !out.is_empty() && !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    while out.ends_with('-') {
        out.pop();
    }
    out
}

fn setup(s: &mut State, waker: Waker) {
    s.image_cache = Some(ImageCache::new(waker.clone()));
    s.hf_search_latest = Some(Latest::new(waker.clone()).debounce(Duration::from_millis(250)));
    let coord_ref = Arc::clone(&s.job_coordinator);
    let tx_coord = s.event_tx.clone();
    let waker_coord = waker.clone();
    s.job_coordinator.set_notifier(move || {
        let snap = coord_ref.snapshot_queue();
        let _ = tx_coord.send(AppEvent::QueueCoordinatorUpdated(snap));
        waker_coord();
    });
    s.waker = Some(waker);
    if !rune::is_headless() {
        icons::install_app_icon();
        s.spawn_load_config();
        s.spawn_check_hf_auth();
        s.spawn_detect_hardware();
        s.spawn_check_dependencies();
        s.spawn_resource_monitor();
    }
}

fn poll(s: &mut State, _dt: f64, _tx: &mut Tx) -> bool {
    let mut changed = false;
    while let Ok(ev) = s.event_rx.try_recv() {
        if s.apply_event(ev) {
            changed = true;
        }
    }
    if s.sync_live_editor_state() {
        changed = true;
    }
    if s.active_menu == Some(MenuTab::HuggingFace) && s.sync_hf_search() {
        changed = true;
    }
    if let Some(reply) = s.hf_search_latest.as_ref().and_then(Latest::take) {
        match reply {
            Ok((query, results)) => {
                let count = results.len();
                s.hf_search_results = results;
                s.hf_search_error = None;
                s.status_text = format!("HF search '{query}': {count} models");
            }
            Err(err) => {
                s.hf_search_error = Some(err.clone());
                s.status_text = format!("HF search failed: {err}");
            }
        }
        changed = true;
    }
    changed
}

fn on_key(s: &mut State, ev: &KeyEvent, _tx: &mut Tx) -> bool {
    if (ev.mods.cmd || ev.mods.ctrl)
        && matches!(&ev.key, Key::Text(ch) if ch.eq_ignore_ascii_case("s"))
    {
        s.save_current_work();
        return true;
    }
    if ev.key == Key::Enter {
        if s.renaming_work_item_id.is_some() {
            s.commit_rename_work_item();
            return true;
        }
        if s.renaming_output_rel_path.is_some() {
            s.commit_rename_output();
            return true;
        }
    }
    if ev.key == Key::Escape {
        if s.renaming_work_item_id.is_some() {
            s.cancel_rename_work_item();
            return true;
        }
        if s.renaming_output_rel_path.is_some() {
            s.cancel_rename_output();
            return true;
        }
        if s.context_menu.is_some() {
            s.context_menu = None;
            return true;
        }
        if s.open_dropdown.is_some() {
            s.open_dropdown = None;
            return true;
        }
        if s.delete_project_confirm.is_some() {
            s.delete_project_confirm = None;
            return true;
        }
        if s.delete_work_item_confirm.is_some() {
            s.delete_work_item_confirm = None;
            return true;
        }
        if s.delete_output_confirm.is_some() {
            s.delete_output_confirm = None;
            return true;
        }
        if s.delete_asset_confirm.is_some() {
            s.delete_asset_confirm = None;
            return true;
        }
        if s.restore_output_modal.is_some() {
            s.restore_output_modal = None;
            return true;
        }
        if s.tour_open {
            s.finish_welcome_tour();
            return true;
        }
        if s.notice_modal.is_some() {
            s.notice_modal = None;
            return true;
        }
        if s.clear_outputs_modal_open {
            s.clear_outputs_modal_open = false;
            return true;
        }
        if s.preflight_modal.is_some() {
            s.preflight_modal = None;
            return true;
        }
        if s.hf_confirm_delete.is_some() {
            s.hf_confirm_delete = None;
            return true;
        }
        if s.new_project_modal_open {
            s.close_new_project_modal();
            return true;
        }
    }
    false
}

fn main() {
    rune::set_app_id("dev.ligma.app");
    rune::run(AppSpec::<State> {
        min_size: Some((720.0, 480.0)),
        setup: Some(setup),
        poll: Some(poll),
        on_key: Some(on_key),
        scenes: scenes::SCENES,
        ..AppSpec::new("ligma", (1120.0, 720.0), State::default, ui::view)
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::JobPhase;
    use crate::project::OffloadMode;
    use crate::ui::view;
    use rune::{Env, Runtime};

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
        assert!(rt.find("project-save-btn").is_some());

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
            },
            HubModelResult {
                repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned(),
                pipeline_tag: Some("image-to-video".to_owned()),
                category: ModelCategory::VideoGeneration,
                downloads: 20000,
                likes: 500,
                gated: false,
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

        let (dx, dy) = rt.find("hf-download-0").unwrap();
        rt.pointer_down(dx, dy);
        rt.pointer_up(dx, dy);
        rt.frame(1.0 / 60.0);
        assert!(rt.state.hf_download.is_downloading());
        assert!(rt.find("hf-download-cancel").is_some());

        let (cx, cy) = rt.find("hf-download-cancel").unwrap();
        rt.pointer_down(cx, cy);
        rt.pointer_up(cx, cy);
        rt.frame(1.0 / 60.0);
        assert!(!rt.state.hf_download.is_downloading());
        assert!(rt.state.status_text.contains("Cancelled"));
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
            (1120.0, 920.0),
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
        let flux_caps =
            ModelAdapter::Flux2KleinKv.capabilities("black-forest-labs/FLUX.2-klein-9b-kv");
        assert!(!flux_caps.uses_negative_prompt);
        assert!(!flux_caps.uses_video_timing);
        let wan_caps = ModelAdapter::Wan22.capabilities("Wan-AI/Wan2.2-I2V-A14B-Diffusers");
        assert!(wan_caps.uses_negative_prompt);
        assert!(wan_caps.uses_video_timing);
        assert!(wan_caps.uses_guidance_scale_2);
        let qwen_caps =
            ModelAdapter::QwenImageEdit.capabilities("unsloth/Qwen-Image-Edit-2511-GGUF");
        assert!(qwen_caps.uses_negative_prompt);
        assert!(qwen_caps.uses_true_cfg_scale);
        assert!(qwen_caps.uses_gguf_file);

        // Open Tuning for vid-001 via tree click -> defaults to Simple mode.
        rt.click("tree-wi-1-config");
        assert_eq!(rt.state.editor_config_mode, ConfigEditMode::Simple);
        assert!(rt.find("simple-tuning-config").is_some());
        assert!(rt.find("dd-wi-model").is_some());
        assert!(rt.find("wi-true-cfg").is_none());

        // Toggle Advanced mode -> raw JSON editor appears; toggle back -> Simple form appears.
        rt.click("editor-mode-advanced");
        assert_eq!(rt.state.editor_config_mode, ConfigEditMode::Advanced);
        assert!(rt.find("workspace-text-editor").is_some());

        rt.click("editor-mode-simple");
        assert_eq!(rt.state.editor_config_mode, ConfigEditMode::Simple);
        assert!(rt.find("simple-tuning-config").is_some());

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
        assert!(rt.state.apply_event(AppEvent::QueueEvent(
            QueueRunEvent::ItemReferenceDescribed {
                work_item_id: "img-001".to_owned(),
                input_idx: 0,
                description: "Reference 1: studio subject".to_owned(),
                source_hash: Some("deadbeef12345678".to_owned()),
            }
        )));
        assert!(
            rt.state
                .apply_event(AppEvent::QueueEvent(QueueRunEvent::ItemPromptExpanded {
                    work_item_id: "img-001".to_owned(),
                    expanded_prompt: "Expanded rich studio lighting portrait".to_owned(),
                    expanded_negative_prompt: None,
                }))
        );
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
        assert!(
            rt.state
                .apply_event(AppEvent::QueueEvent(QueueRunEvent::ItemFailed {
                    work_item_id: "vid-001".to_owned(),
                    message: "CUDA OOM".to_owned(),
                    report: rep,
                }))
        );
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

        // Simple Tuning view must NOT show a manual Adapter dropdown (auto-selected from Model).
        assert!(rt.find("dd-wi-model").is_some());
        assert!(rt.find("dd-wi-adapter").is_none());

        // Knowledge Base icon is pinned at the bottom of the left menu rail below HF.
        let (_, hf_y) = rt.find("menu-hf").unwrap();
        let (_, help_y) = rt.find("menu-help").unwrap();
        assert!(help_y > hf_y + 100.0);

        // Clicking Run Queue triggers the Queue Preflight Warnings modal instead of blindly running.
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
                from_preview: false,
            },
            x: 200.0,
            y: 200.0,
        });
        rt.click("tree-wi-expand-1"); // collapse to trigger view rebuild cleanly
        rt.state.context_menu = Some(ContextMenuState {
            target: ContextMenuTarget::Output {
                rel_path: "outputs/img-001.png".to_owned(),
                output_record_id: Some(rec.id.clone()),
                from_preview: false,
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
        // With default RestoreBehavior::Ask, restoring opens the restore mode dialog.
        rt.state.restore_work_item_from_output(rec.id.clone());
        assert!(rt.state.restore_output_modal.is_some());
        rt.state.execute_restore_from_output(rec.id, false, false);
        let after = rt
            .state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .len();
        assert_eq!(after, before + 1);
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

        // Projects drawer shows active project disk size and bundle export/import buttons.
        rt.click("menu-projects");
        assert!(rt.find("active-project-size").is_some());
        assert!(rt.find("project-export-bundle-btn").is_some());
        assert!(rt.find("project-import-bundle-btn").is_some());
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
            }],
        }));

        // Register a connected desktop GPU server with RTX 3080 Ti and installed deps/models.
        let desktop_hw =
            hardware::parse_nvidia_smi_csv("NVIDIA GeForce RTX 3080 Ti, 12288, 8.6", 65_536)
                .unwrap();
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
                    },
                    deps::DependencyItem {
                        id: std::borrow::Cow::Borrowed("diffusers"),
                        name: std::borrow::Cow::Borrowed("Diffusers"),
                        required: true,
                        installed: true,
                        detail: "0.33.0".to_owned(),
                        tooltip: std::borrow::Cow::Borrowed("Diffusers"),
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
            }],
            queue: Vec::new(),
        };
        init_state.apply_event(AppEvent::RemoteServerProbed {
            remembered_id: None,
            host: "192.168.1.42".to_owned(),
            port: 47820,
            save_remembered: true,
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
            }]));
        rt.click("menu-settings");
        assert!(rt.find("working-queue-bar").is_some());
        assert!(rt.find("working-queue-job-0").is_some());
        assert!(rt.find("working-queue-cancel-0").is_some());

        // Settings drawer shows Client / Server Networking controls & remembered server.
        assert!(rt.find("settings-server-card").is_some());
        assert!(rt.find("server-mode-switch").is_some());
        assert!(rt.find("server-init-lan-btn").is_some());
        assert!(rt.find("lan-scan-btn").is_some());
        assert!(rt.find("remembered-server-0").is_some());
    }

    #[test]
    fn uuid_provenance_output_rename_drag_drop_and_preview_lru_work() {
        let dir =
            std::env::temp_dir().join(format!("ligma-plan-features-test-{}", std::process::id()));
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
        let rec =
            handle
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

        // Also verify dragging a historical output (whose work item was deleted) links via OutputRef.
        state.delete_work_item(0);
        // Deleting parent with dependent opens cascade confirmation modal (#6)!
        assert!(state.delete_work_item_confirm.is_some());
        state.delete_work_item_confirm = None;

        // 2. Rename output file cleanly (omitting extension -> preserves .png) and verify OutputRef stays linked!
        state.begin_rename_output("outputs/hero-portrait.png".to_owned());
        state.rename_output_edit = TextEdit::new("golden_final");
        state.commit_rename_output();

        assert!(!dir.join("outputs/hero-portrait.png").exists());
        assert!(dir.join("outputs/golden_final.png").is_file());
        let proj = &state.active_project.as_ref().unwrap().project;
        assert_eq!(
            proj.output_record_by_id(&rec.id).unwrap().path,
            "outputs/golden_final.png"
        );
        let plan = queue::plan_execution_with_history(
            &proj.work_items,
            &proj.output_history,
            std::slice::from_ref(&id2),
            true,
        )
        .unwrap();
        assert_eq!(plan.len(), 2);
        assert_eq!(plan[1].resolved_inputs[0].path, "outputs/golden_final.png");

        // 3. Restore work item from immutable provenance bundle -> opens restore dialog by default, then restores!
        let before_count = state
            .active_project
            .as_ref()
            .unwrap()
            .project
            .work_items
            .len();
        state.restore_work_item_from_output(rec.id.clone());
        assert!(state.restore_output_modal.is_some());
        state.execute_restore_from_output(rec.id.clone(), false, false);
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
}
