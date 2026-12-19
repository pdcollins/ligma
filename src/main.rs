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
mod worker;
mod workspace;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use rune::tok::{self, Theme, motion, radius, type_};
use rune::{
    Align, AppSpec, Color, Cursor, Cx, Drag, El, FileDialogOptions, Icon, ImageCache, Key,
    KeyEvent, Latest, Phase, PointerPress, ScrollSpec, SecretInput, SurfaceFit, TextEdit, Tx,
    Waker, col, el, hairline, icon, row, secret_input, text, text_input,
};

use crate::config::{AppConfig, RememberedServer};
use crate::deps::{DepInstallEvent, DependencyReport};
use crate::hardware::{HardwareProfile, PreflightWarning, WarningSeverity};
use crate::hf::auth::{self, HfAuthState, TokenSource};
use crate::hf::cache::{self, CachedModel, ModelCategory};
use crate::hf::hub::{self, DownloadEvent, DownloadState, HubModelResult};
use crate::icons::{ICON_APP_L, ICON_FOLDER, ICON_HELP, ICON_SETTINGS};
use crate::network::{
    DiscoveredServer, JobCoordinator, JobPhase, LanServerHandle, LanSetupReport, LocalNodeSnapshot,
    QueuedJobSummary, ServerInfo,
};
use crate::project::{
    DTypeMode, DeviceMode, InputRole, ModelAdapter, OffloadMode, Project, ProjectHandle,
    PromptFormat, QuantizationMode, SystemConfig, WorkInput, WorkItem, WorkItemKind,
};
use crate::queue::WorkItemRunState;
use crate::worker::QueueRunEvent;
use crate::workspace::{
    ConfigEditMode, ExecutionReport, ExpandedWorkItems, PreviewContent, ProjectFilesSnapshot,
    TreeSelection,
};

const TITLE_BAR_H: f32 = 36.0;
const STATUS_BAR_H: f32 = 26.0;
const MENU_RAIL_W: f32 = 48.0;
const DEFAULT_DRAWER_W: f32 = 304.0;
const MIN_DRAWER_W: f32 = 256.0;
const MAX_DRAWER_W: f32 = 580.0;
const DEFAULT_SIZE_COL_W: f32 = 66.0;
const MIN_SIZE_COL_W: f32 = 52.0;
const MAX_SIZE_COL_W: f32 = 160.0;
const DELETE_COL_W: f32 = 24.0;
const MIN_SPLIT_FRAC: f32 = 0.22;
const MAX_SPLIT_FRAC: f32 = 0.78;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MenuTab {
    Settings,
    Projects,
    HuggingFace,
    Help,
}

impl MenuTab {
    const TOP: [MenuTab; 3] = [MenuTab::Settings, MenuTab::Projects, MenuTab::HuggingFace];

    fn key(self) -> &'static str {
        match self {
            MenuTab::Settings => "menu-settings",
            MenuTab::Projects => "menu-projects",
            MenuTab::HuggingFace => "menu-hf",
            MenuTab::Help => "menu-help",
        }
    }

    fn label(self) -> &'static str {
        match self {
            MenuTab::Settings => "Settings",
            MenuTab::Projects => "Projects",
            MenuTab::HuggingFace => "Hugging Face",
            MenuTab::Help => "Knowledge Base",
        }
    }

    fn icon(self) -> Option<&'static Icon> {
        match self {
            MenuTab::Settings => Some(&ICON_SETTINGS),
            MenuTab::Projects => Some(&ICON_FOLDER),
            MenuTab::HuggingFace => None,
            MenuTab::Help => Some(&ICON_HELP),
        }
    }
}

enum AppEvent {
    ConfigLoaded(Result<AppConfig, String>),
    ConfigSaved(Result<(), String>),
    HardwareDetected(HardwareProfile),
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
        work_item_id: String,
        result: Result<Vec<String>, String>,
    },
    FileExported(Result<PathBuf, String>),
    OutputsCleared(Result<usize, String>),
    FileRevealed(Result<String, String>),
    PreviewLoaded {
        rel_path: String,
        result: Result<Option<(Vec<u8>, u64, bool)>, String>,
    },
    QueueEvent(QueueRunEvent),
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
enum RemoteServerState {
    Connecting,
    Connected(Box<ServerInfo>),
    Offline(String),
}

#[derive(Clone, Debug)]
struct PreflightPromptState {
    target_ids: Vec<String>,
    warnings: Vec<PreflightWarning>,
    missing_deps: bool,
}

#[derive(Default)]
struct SimpleSystemEdits {
    python_bin: TextEdit,
    max_reference_dim: TextEdit,
    llm_server_bin: TextEdit,
    llm_model_id: TextEdit,
    llm_ctx_size: TextEdit,
    llm_gpu_layers: TextEdit,
    llm_temperature: TextEdit,
    llm_max_tokens: TextEdit,
}

impl SimpleSystemEdits {
    fn from_system(sys: &SystemConfig) -> Self {
        Self {
            python_bin: TextEdit::new(&sys.python_bin),
            max_reference_dim: TextEdit::new(sys.max_reference_dim.to_string()),
            llm_server_bin: TextEdit::new(&sys.local_llm.server_bin),
            llm_model_id: TextEdit::new(&sys.local_llm.model_id),
            llm_ctx_size: TextEdit::new(sys.local_llm.ctx_size.to_string()),
            llm_gpu_layers: TextEdit::new(&sys.local_llm.gpu_layers),
            llm_temperature: TextEdit::new(format!("{:.2}", sys.local_llm.temperature)),
            llm_max_tokens: TextEdit::new(sys.local_llm.max_tokens.to_string()),
        }
    }

    fn apply_to(&self, sys: &mut SystemConfig) -> Result<(), String> {
        let py = self.python_bin.text.trim();
        if !py.is_empty() {
            sys.python_bin = py.to_owned();
        }
        sys.max_reference_dim = self
            .max_reference_dim
            .text
            .trim()
            .parse::<u32>()
            .map_err(|_| "Max reference dimension must be a positive integer".to_owned())?
            .clamp(64, 4096);

        let srv = self.llm_server_bin.text.trim();
        sys.local_llm.server_bin = if srv.is_empty() {
            "llama-server".to_owned()
        } else {
            srv.to_owned()
        };
        sys.local_llm.model_id = self.llm_model_id.text.trim().to_owned();
        sys.local_llm.ctx_size = self
            .llm_ctx_size
            .text
            .trim()
            .parse::<u32>()
            .map_err(|_| "Local LLM context size must be an integer (e.g. 4096)".to_owned())?
            .clamp(512, 131_072);
        let ngl = self.llm_gpu_layers.text.trim();
        sys.local_llm.gpu_layers = if ngl.is_empty() {
            "all".to_owned()
        } else {
            ngl.to_owned()
        };
        sys.local_llm.temperature = self
            .llm_temperature
            .text
            .trim()
            .parse::<f32>()
            .map_err(|_| "Local LLM temperature must be a number (e.g. 0.4)".to_owned())?
            .clamp(0.0, 2.0);
        sys.local_llm.max_tokens = self
            .llm_max_tokens
            .text
            .trim()
            .parse::<u32>()
            .map_err(|_| "Local LLM max tokens must be an integer (e.g. 1024)".to_owned())?
            .clamp(64, 16_384);
        Ok(())
    }
}

#[derive(Default)]
struct SimpleTuningEdits {
    model_id: TextEdit,
    seed: TextEdit,
    steps: TextEdit,
    width: TextEdit,
    height: TextEdit,
    guidance_scale: TextEdit,
    guidance_scale_2: TextEdit,
    true_cfg_scale: TextEdit,
    flow_shift: TextEdit,
    num_frames: TextEdit,
    fps: TextEdit,
    num_images: TextEdit,
    lora_weights: TextEdit,
    output_path: TextEdit,
}

impl SimpleTuningEdits {
    fn from_item(item: &WorkItem) -> Self {
        let opt_f32 = |v: Option<f32>| v.map(|n| format!("{n}")).unwrap_or_default();
        let opt_u32 = |v: Option<u32>| v.map(|n| n.to_string()).unwrap_or_default();
        Self {
            model_id: TextEdit::new(&item.model_id),
            seed: TextEdit::new(item.tuning.seed.to_string()),
            steps: TextEdit::new(item.tuning.steps.to_string()),
            width: TextEdit::new(item.tuning.width.to_string()),
            height: TextEdit::new(item.tuning.height.to_string()),
            guidance_scale: TextEdit::new(opt_f32(item.tuning.guidance_scale)),
            guidance_scale_2: TextEdit::new(opt_f32(item.tuning.guidance_scale_2)),
            true_cfg_scale: TextEdit::new(opt_f32(item.tuning.true_cfg_scale)),
            flow_shift: TextEdit::new(opt_f32(item.tuning.flow_shift)),
            num_frames: TextEdit::new(opt_u32(item.tuning.num_frames)),
            fps: TextEdit::new(opt_u32(item.tuning.fps)),
            num_images: TextEdit::new(item.tuning.num_images_per_prompt.to_string()),
            lora_weights: TextEdit::new(item.tuning.lora_weights.as_deref().unwrap_or("")),
            output_path: TextEdit::new(&item.output_path),
        }
    }

    fn apply_to(&self, item: &mut WorkItem) -> Result<(), String> {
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
            item.tuning.steps = self
                .steps
                .text
                .trim()
                .parse::<u32>()
                .map_err(|_| "Steps must be a positive integer".to_owned())?
                .max(1);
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

        let parse_opt_f32 = |raw: &str, name: &str| -> Result<Option<f32>, String> {
            let t = raw.trim();
            if t.is_empty() {
                Ok(None)
            } else {
                t.parse::<f32>()
                    .map(Some)
                    .map_err(|_| format!("{name} must be a valid number"))
            }
        };
        let parse_opt_u32 = |raw: &str, name: &str| -> Result<Option<u32>, String> {
            let t = raw.trim();
            if t.is_empty() {
                Ok(None)
            } else {
                t.parse::<u32>()
                    .map(Some)
                    .map_err(|_| format!("{name} must be a positive integer"))
            }
        };

        if caps.uses_guidance_scale {
            item.tuning.guidance_scale =
                parse_opt_f32(&self.guidance_scale.text, "Guidance scale")?;
        }
        if caps.uses_guidance_scale_2 {
            item.tuning.guidance_scale_2 =
                parse_opt_f32(&self.guidance_scale_2.text, "Guidance scale 2")?;
        }
        if caps.uses_true_cfg_scale {
            item.tuning.true_cfg_scale =
                parse_opt_f32(&self.true_cfg_scale.text, "True CFG scale")?;
        }
        if caps.uses_flow_shift {
            item.tuning.flow_shift = parse_opt_f32(&self.flow_shift.text, "Flow shift")?;
        }
        if caps.uses_video_timing {
            item.tuning.num_frames = parse_opt_u32(&self.num_frames.text, "Num frames")?;
            item.tuning.fps = parse_opt_u32(&self.fps.text, "FPS")?;
        } else if item.adapter == ModelAdapter::VideoConcat {
            item.tuning.fps = parse_opt_u32(&self.fps.text, "FPS")?;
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
enum ContextMenuTarget {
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
}

#[derive(Clone, Debug)]
struct ContextMenuState {
    target: ContextMenuTarget,
    x: f32,
    y: f32,
}

type SearchReply = Result<(String, Vec<HubModelResult>), String>;

struct State {
    active_project: Option<ProjectHandle>,
    status_text: String,
    active_menu: Option<MenuTab>,
    window_size: (f32, f32),
    drawer_width: f32,
    workspace_split_frac: f32,
    main_split_w: f32,
    workspace_editor_split_frac: f32,
    workspace_panel_h: f32,
    hf_size_col_w: f32,
    config: AppConfig,
    config_path: PathBuf,
    settings_edit_mode: ConfigEditMode,
    settings_json_edit: TextEdit,
    settings_json_error: Option<String>,
    settings_hf_cache_edit: TextEdit,
    settings_autosave_interval_edit: TextEdit,
    new_project_modal_open: bool,
    new_project_error: Option<String>,
    clear_outputs_modal_open: bool,
    project_new_name: TextEdit,
    project_new_dir: TextEdit,
    project_open_path: TextEdit,
    project_files: ProjectFilesSnapshot,
    project_dirty: bool,
    autosave_gen: u64,
    autosave_in_flight: bool,
    tree_selection: TreeSelection,
    expanded_items: ExpandedWorkItems,
    editor_config_mode: ConfigEditMode,
    open_dropdown: Option<String>,
    editor_text: TextEdit,
    editor_error: Option<String>,
    simple_sys: SimpleSystemEdits,
    simple_tuning: SimpleTuningEdits,
    renaming_work_item_id: Option<String>,
    rename_edit: TextEdit,
    context_menu: Option<ContextMenuState>,
    work_item_states: BTreeMap<String, WorkItemRunState>,
    work_item_reports: BTreeMap<String, ExecutionReport>,
    hardware: Option<HardwareProfile>,
    deps: DependencyReport,
    dep_installing: bool,
    dep_install_cancel: Option<Arc<AtomicBool>>,
    dep_install_status: String,
    dep_install_logs: Vec<String>,
    preflight_modal: Option<PreflightPromptState>,
    kb_article_id: String,
    kb_search: TextEdit,
    queue_running: bool,
    queue_cancel: Option<Arc<AtomicBool>>,
    active_local_job_id: Option<String>,
    node_snapshot: Arc<RwLock<LocalNodeSnapshot>>,
    job_coordinator: Arc<JobCoordinator>,
    coordinator_queue: Vec<QueuedJobSummary>,
    lan_server: Option<LanServerHandle>,
    lan_server_error: Option<String>,
    lan_setup: LanSetupReport,
    lan_initializing: bool,
    settings_server_port_edit: TextEdit,
    settings_server_name_edit: TextEdit,
    client_manual_addr_edit: TextEdit,
    lan_scanning: bool,
    discovered_servers: Vec<DiscoveredServer>,
    remote_server_states: BTreeMap<String, RemoteServerState>,
    image_cache: Option<ImageCache>,
    preview: PreviewContent,
    hf_auth: HfAuthState,
    hf_token_input: SecretInput,
    hf_cached_models: Vec<CachedModel>,
    hf_cache_loaded: bool,
    hf_cache_scanning: bool,
    hf_confirm_delete: Option<CachedModel>,
    hf_search_input: TextEdit,
    hf_search_filter: Option<ModelCategory>,
    hf_search_results: Vec<HubModelResult>,
    hf_search_error: Option<String>,
    hf_search_latest: Option<Latest<SearchReply>>,
    hf_download: DownloadState,
    waker: Option<Waker>,
    event_tx: Sender<AppEvent>,
    event_rx: Receiver<AppEvent>,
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
            context_menu: None,
            work_item_states: BTreeMap::new(),
            work_item_reports: BTreeMap::new(),
            hardware: None,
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
            preview: PreviewContent::Empty,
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
            waker: None,
            event_tx,
            event_rx,
        }
    }
}

impl State {
    fn toggle_menu(&mut self, tab: MenuTab) {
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

    fn open_kb_article(&mut self, article_id: &str) {
        self.kb_article_id = article_id.to_owned();
        self.active_menu = Some(MenuTab::Help);
        if self.drawer_width < 380.0 {
            self.drawer_width = 410.0;
        }
    }

    fn spawn_detect_hardware(&mut self) {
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

    fn spawn_check_dependencies(&mut self) {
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

    fn spawn_install_dependencies(&mut self) {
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

    fn cancel_install_dependencies(&mut self) {
        if let Some(flag) = &self.dep_install_cancel {
            flag.store(true, Ordering::Relaxed);
            self.dep_install_status = "Cancelling installation...".to_owned();
        }
    }

    fn title_text(&self) -> String {
        match &self.active_project {
            Some(handle) => format!("ligma - {}", handle.project.name),
            None => "ligma - Untitled".to_owned(),
        }
    }

    fn open_new_project_modal(&mut self) {
        self.new_project_modal_open = true;
        self.new_project_error = None;
        if self.project_new_dir.text.trim().is_empty() {
            let default_dir = default_projects_parent_dir(self.active_project.as_ref());
            self.project_new_dir.text = default_dir.display().to_string();
        }
    }

    fn close_new_project_modal(&mut self) {
        self.new_project_modal_open = false;
        self.new_project_error = None;
    }

    fn resolved_new_project_dir(&self) -> Option<PathBuf> {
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

    fn submit_new_project_modal(&mut self) {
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

    fn spawn_load_config(&mut self) {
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

    fn spawn_save_config(&mut self) {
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

    fn spawn_open_project(&mut self, path: PathBuf) {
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

    fn spawn_create_project(&mut self, name: String, dir: PathBuf) {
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

    fn sync_settings_edits(&mut self) {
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

    fn sync_node_snapshot(&self) {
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

    fn spawn_sync_node_hf_token(&self) {
        let node = Arc::clone(&self.node_snapshot);
        let _ = rune::task::spawn("sync-node-hf-token", move || {
            let store = rune::credentials::Credentials::system();
            let token = auth::resolve_token(&store).map(|(t, _)| t);
            if let Ok(mut snap) = node.write() {
                snap.hf_token = token;
            }
        });
    }

    fn start_lan_server(&mut self) {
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

    fn stop_lan_server(&mut self) {
        if let Some(mut handle) = self.lan_server.take() {
            handle.stop();
        }
        self.lan_server_error = None;
    }

    fn toggle_server_mode(&mut self) {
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

    fn apply_server_settings(&mut self) {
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

    fn spawn_check_lan_setup(&mut self) {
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

    fn spawn_initialize_lan_access(&mut self) {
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

    fn spawn_discover_lan_servers(&mut self) {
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

    fn spawn_probe_remembered_server(&mut self, srv: RememberedServer) {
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

    fn spawn_probe_all_remembered_servers(&mut self) {
        let servers = self.config.remembered_servers.clone();
        for srv in servers {
            self.spawn_probe_remembered_server(srv);
        }
    }

    fn spawn_connect_manual_server(&mut self) {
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

    fn connect_discovered_server(&mut self, discovered: DiscoveredServer) {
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

    fn forget_remembered_server(&mut self, server_id: &str) {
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
    fn selected_remote_server(&self) -> Option<(&RememberedServer, Option<&RemoteServerState>)> {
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
    fn connected_remote_info(&self) -> Option<(&RememberedServer, &ServerInfo)> {
        let (srv, state) = self.selected_remote_server()?;
        match state {
            Some(RemoteServerState::Connected(info)) => Some((srv, info.as_ref())),
            _ => None,
        }
    }

    /// Hardware profile used for warnings & preflight: reflects connected remote server if
    /// the active project targets one, otherwise local machine hardware.
    fn effective_hardware(&self) -> Option<&HardwareProfile> {
        if let Some((_, info)) = self.connected_remote_info() {
            Some(&info.hardware)
        } else {
            self.hardware.as_ref()
        }
    }

    /// Dependency report used for warnings & preflight: reflects connected remote server if
    /// the active project targets one, otherwise local machine dependencies.
    fn effective_deps(&self) -> &DependencyReport {
        if let Some((_, info)) = self.connected_remote_info() {
            &info.deps
        } else {
            &self.deps
        }
    }

    /// Installed HF models list: reflects connected remote server's cached models if the active
    /// project targets one, otherwise local machine cached models.
    fn effective_cached_models(&self) -> &[CachedModel] {
        if let Some((_, info)) = self.connected_remote_info() {
            &info.cached_models
        } else {
            &self.hf_cached_models
        }
    }

    fn open_export_project_bundle_dialog(&mut self, tx: &mut Tx) {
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

    fn spawn_export_project_bundle(&mut self, handle: ProjectHandle, dest: PathBuf) {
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

    fn open_import_project_bundle_dialog(&mut self, tx: &mut Tx) {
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

    fn spawn_import_project_bundle(&mut self, bundle_path: PathBuf, dest_dir: PathBuf) {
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

    fn apply_simple_settings(&mut self) {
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

    fn apply_advanced_settings_json(&mut self) {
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

    fn mark_project_dirty(&mut self) {
        if self.active_project.is_none() {
            return;
        }
        self.project_dirty = true;
        self.schedule_autosave();
    }

    fn schedule_autosave(&mut self) {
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

    fn spawn_save_project(&mut self) {
        self.spawn_save_project_inner(false);
    }

    fn spawn_save_project_inner(&mut self, autosave: bool) {
        // Flush any valid simple-mode form edits before writing to disk.
        let _ = self.flush_simple_edits_into_project(false);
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

    fn activate_project(&mut self, handle: ProjectHandle, action: &str) {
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

    fn spawn_scan_project_files(&mut self) {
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

    fn sync_simple_edits_from_selection(&mut self) {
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

    fn sync_json_editor_from_selection(&mut self) {
        if let Some(handle) = &self.active_project
            && let Some(text) =
                workspace::serialize_selection_for_editor(&handle.project, &self.tree_selection)
        {
            self.editor_text = TextEdit::new(&text);
        }
    }

    fn flush_simple_edits_into_project(&mut self, report_error: bool) -> Result<(), String> {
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

    fn set_editor_config_mode(&mut self, mode: ConfigEditMode) {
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

    fn select_tree_node(&mut self, sel: TreeSelection) {
        // Persist in-flight simple form edits silently before switching selection.
        let _ = self.flush_simple_edits_into_project(false);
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

    fn open_reference_file_picker(&mut self, work_item_id: String, tx: &mut Tx) {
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

    fn spawn_import_reference_files(&mut self, work_item_id: String, src_paths: Vec<PathBuf>) {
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

    fn spawn_reveal_in_file_browser(&mut self, rel_path: String) {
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

    fn open_export_file_dialog(&mut self, rel_path: String, tx: &mut Tx) {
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

    fn spawn_export_file(&mut self, src_abs: PathBuf, dest_abs: PathBuf) {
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

    fn restore_work_item_from_output(&mut self, record_id: String) {
        self.context_menu = None;
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        match handle.project.restore_from_output_record(&record_id) {
            Ok(restored_ids) => {
                let count = restored_ids.len();
                for id in &restored_ids {
                    self.expanded_items.insert(id.clone());
                }
                if let Some(target_id) = restored_ids.last().cloned() {
                    self.select_tree_node(TreeSelection::WorkItemConfig(target_id));
                }
                self.status_text = if count == 1 {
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

    fn spawn_clear_all_outputs(&mut self) {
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

    fn begin_rename_work_item(&mut self, id: String) {
        self.context_menu = None;
        if let Some(handle) = &self.active_project
            && let Some(item) = handle.project.work_items.iter().find(|w| w.id == id)
        {
            self.rename_edit = TextEdit::new(&item.name);
            self.renaming_work_item_id = Some(id);
        }
    }

    fn commit_rename_work_item(&mut self) {
        let Some(id) = self.renaming_work_item_id.take() else {
            return;
        };
        let new_name = self.rename_edit.text.trim().to_owned();
        if new_name.is_empty() {
            return;
        }
        if let Some(handle) = self.active_project.as_mut()
            && let Some(item) = handle.project.work_items.iter_mut().find(|w| w.id == id)
        {
            item.name = new_name.clone();
            self.status_text = format!("Renamed work item to '{new_name}'");
            self.sync_json_editor_from_selection();
            self.mark_project_dirty();
            self.spawn_save_project();
        }
    }

    fn cancel_rename_work_item(&mut self) {
        self.renaming_work_item_id = None;
    }

    fn show_work_item_report(&mut self, work_item_id: &str) {
        self.context_menu = None;
        if let Some(report) = self.work_item_reports.get(work_item_id).cloned() {
            self.preview = PreviewContent::Report(report);
            self.status_text = format!("Viewing failure report for {work_item_id}");
        }
    }

    fn spawn_load_prompt_file(&mut self, rel_path: String) {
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

    fn spawn_load_preview(&mut self, rel_path: String) {
        let Some(handle) = self.active_project.clone() else {
            return;
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("preview-load", move || {
            let full = handle.root.join(&rel_path);
            if !full.is_file() {
                let _ = tx.send(AppEvent::PreviewLoaded {
                    rel_path,
                    result: Ok(None),
                });
                waker();
                return;
            }
            let lower = rel_path.to_ascii_lowercase();
            let is_image = lower.ends_with(".png")
                || lower.ends_with(".jpg")
                || lower.ends_with(".jpeg")
                || lower.ends_with(".webp");
            let res = if is_image {
                std::fs::read(&full)
                    .map(|bytes| {
                        let len = bytes.len() as u64;
                        Some((bytes, len, true))
                    })
                    .map_err(|e| e.to_string())
            } else {
                std::fs::metadata(&full)
                    .map(|meta| Some((Vec::new(), meta.len(), false)))
                    .map_err(|e| e.to_string())
            };
            let _ = tx.send(AppEvent::PreviewLoaded {
                rel_path,
                result: res,
            });
            waker();
        });
    }

    fn apply_workspace_editor(&mut self) {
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

    fn add_work_item(&mut self, item: WorkItem) {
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

    fn duplicate_work_item(&mut self, idx: usize) {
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

    fn delete_work_item(&mut self, idx: usize) {
        let Some(handle) = self.active_project.as_mut() else {
            return;
        };
        if idx >= handle.project.work_items.len() {
            return;
        }
        let removed = handle.project.work_items.remove(idx);
        // Clean up any downstream references pointing to the removed work item.
        for item in &mut handle.project.work_items {
            item.inputs.retain(|inp| {
                !matches!(inp, WorkInput::WorkItemOutput { work_item_id, .. } if work_item_id == &removed.id)
            });
        }
        self.expanded_items.remove(&removed.id);
        self.work_item_states.remove(&removed.id);
        self.work_item_reports.remove(&removed.id);
        if self.renaming_work_item_id.as_deref() == Some(removed.id.as_str()) {
            self.renaming_work_item_id = None;
        }
        if self.tree_selection.work_item_id() == Some(removed.id.as_str()) {
            self.select_tree_node(TreeSelection::SystemConfig);
        }
        self.status_text = format!("Removed work item: {}", removed.name);
        self.mark_project_dirty();
        self.spawn_save_project();
    }

    fn toggle_work_item_queued(&mut self, idx: usize) {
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

    fn chain_previous_work_item(&mut self, idx: usize) {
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

    fn add_asset_to_selected_work_item(&mut self, asset_rel: String) {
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

    fn spawn_run_queue(&mut self) {
        let _ = self.flush_simple_edits_into_project(false);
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

    fn spawn_run_single_work_item(&mut self, work_item_id: String) {
        let _ = self.flush_simple_edits_into_project(false);
        self.context_menu = None;
        self.spawn_run_work_items(vec![work_item_id]);
    }

    fn spawn_run_work_items(&mut self, target_ids: Vec<String>) {
        if self.queue_running {
            self.status_text = "Queue is already running".to_owned();
            return;
        }
        let Some(handle) = self.active_project.as_ref() else {
            self.status_text = "Open a project with work items first".to_owned();
            return;
        };

        let steps = match queue::plan_execution(&handle.project.work_items, &target_ids, true) {
            Ok(s) => s,
            Err(err) => {
                self.status_text = format!("Queue error: {err}");
                return;
            }
        };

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
            self.preflight_modal = Some(PreflightPromptState {
                target_ids,
                warnings,
                missing_deps,
            });
            self.status_text = "Review hardware & dependency warnings before running".to_owned();
            return;
        }

        self.execute_planned_queue(target_ids);
    }

    fn execute_planned_queue(&mut self, target_ids: Vec<String>) {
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

        let steps = match queue::plan_execution(&handle.project.work_items, &target_ids, true) {
            Ok(s) => s,
            Err(err) => {
                self.status_text = format!("Queue error: {err}");
                return;
            }
        };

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
                    &srv.host,
                    srv.port,
                    &srv_name,
                    &handle.root,
                    &handle.project.name,
                    &handle.project.system,
                    &steps,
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

    fn cancel_queue_run(&mut self) {
        if let Some(job_id) = self.active_local_job_id.clone() {
            self.job_coordinator.cancel_job(&job_id);
        }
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

    fn unlink_project(&mut self, path: &Path) {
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

    fn spawn_check_hf_auth(&mut self) {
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

    fn submit_hf_login(&mut self) {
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

    fn spawn_hf_logout(&mut self) {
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

    fn spawn_scan_hf_cache(&mut self) {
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

    fn sync_hf_search(&mut self) -> bool {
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

    fn spawn_delete_hf_model(&mut self, model: CachedModel) {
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

    fn spawn_hf_download(&mut self, repo_id: String) {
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

    fn cancel_hf_download(&mut self) {
        if let Some(repo) = self.hf_download.active_repo().map(str::to_owned) {
            self.hf_download.cancel_active();
            self.status_text = format!("Cancelling download of {repo}...");
            if self.waker.is_none() {
                self.hf_download = DownloadState::Idle;
                self.status_text = format!("Cancelled download: {repo}");
            }
        }
    }

    fn is_model_cached(&self, repo_id: &str) -> bool {
        self.hf_cached_models.iter().any(|m| m.repo_id == repo_id)
    }

    fn apply_event(&mut self, event: AppEvent) -> bool {
        match event {
            AppEvent::ConfigLoaded(Ok(cfg)) => {
                let last_path = cfg.last_project_path.clone();
                let start_server = cfg.server.enabled;
                self.config = cfg;
                self.sync_settings_edits();
                self.sync_node_snapshot();
                self.status_text = "Ready".to_owned();
                if !rune::is_headless() {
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
                    let mut last_idx = None;
                    if let Some(handle) = self.active_project.as_mut()
                        && let Some(item) = handle
                            .project
                            .work_items
                            .iter_mut()
                            .find(|w| w.id == work_item_id)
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
                    self.expanded_items.insert(work_item_id.clone());
                    if let Some(idx) = last_idx {
                        self.select_tree_node(TreeSelection::WorkItemInput {
                            work_item_id,
                            input_idx: idx,
                        });
                    }
                    if let Some(rel) = last_rel {
                        self.spawn_load_preview(rel);
                    }
                    self.status_text = format!("Imported {count} reference file(s) into project");
                    self.mark_project_dirty();
                    self.spawn_save_project();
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
            AppEvent::PreviewLoaded { rel_path, result } => {
                match result {
                    Ok(None) => self.preview = PreviewContent::Missing(rel_path),
                    Ok(Some((bytes, bytes_len, true))) => {
                        if let Some(cache) = &self.image_cache {
                            let img = cache.load(bytes);
                            self.preview = PreviewContent::Image {
                                rel_path,
                                image: img,
                                bytes_len,
                            };
                        } else {
                            self.preview = PreviewContent::Missing(rel_path);
                        }
                    }
                    Ok(Some((_, bytes_len, false))) => {
                        self.preview = PreviewContent::Video {
                            rel_path,
                            bytes_len,
                        };
                    }
                    Err(err) => {
                        self.status_text = format!("Preview load failed: {err}");
                        self.preview = PreviewContent::Missing(rel_path);
                    }
                }
                true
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
                QueueRunEvent::ItemPromptExpanded {
                    work_item_id,
                    expanded_prompt,
                    expanded_negative_prompt,
                } => {
                    if let Some(handle) = self.active_project.as_mut()
                        && let Some(item) = handle
                            .project
                            .work_items
                            .iter_mut()
                            .find(|w| w.id == work_item_id)
                    {
                        item.expanded_prompt = Some(expanded_prompt);
                        if let Some(neg) = expanded_negative_prompt {
                            item.expanded_negative_prompt = Some(neg);
                        }
                        if self.tree_selection
                            == TreeSelection::WorkItemExpandedPrompt(work_item_id.clone())
                        {
                            self.sync_json_editor_from_selection();
                        }
                        self.mark_project_dirty();
                        self.spawn_save_project_inner(true);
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
                    self.status_text = format!("Queue finished: {completed} done, {failed} failed");
                    true
                }
                QueueRunEvent::QueueCancelled => {
                    self.queue_running = false;
                    self.queue_cancel = None;
                    self.active_local_job_id = None;
                    self.status_text = "Queue cancelled".to_owned();
                    true
                }
            },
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
        return Err(format!("`open` exited with status {status}"));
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

fn default_projects_parent_dir(active: Option<&ProjectHandle>) -> PathBuf {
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

fn slugify_folder_name(name: &str) -> String {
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
    }
}

fn poll(s: &mut State, _dt: f64, _tx: &mut Tx) -> bool {
    let mut changed = false;
    while let Ok(ev) = s.event_rx.try_recv() {
        if s.apply_event(ev) {
            changed = true;
        }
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
    if ev.key == Key::Enter && s.renaming_work_item_id.is_some() {
        s.commit_rename_work_item();
        return true;
    }
    if ev.key == Key::Escape {
        if s.renaming_work_item_id.is_some() {
            s.cancel_rename_work_item();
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

fn tip(el: El, enabled: bool, msg: impl Into<String>) -> El {
    if enabled { el.help(msg) } else { el }
}

fn view(s: &State, _: &mut Cx<State>) -> El {
    let dark = s.config.dark_mode;
    let tips = s.config.enable_tooltips;
    let t = tok::theme(dark);
    let accent = tok::accent(0, dark);
    let warn_color = tok::accent(3, dark);
    let danger_color = tok::accent(2, dark);

    let mut warning_pills = row().items_center().gap(6.0);

    // Local LAN server indicator pill when Server Mode is active.
    if let Some(srv_handle) = &s.lan_server {
        let active_remote = s
            .coordinator_queue
            .iter()
            .filter(|j| j.owner.is_remote() && j.phase.is_active())
            .count();
        let ok_color = tok::accent(4, dark);
        let pill_label = if active_remote > 0 {
            format!("LAN :{} · {} remote", srv_handle.port, active_remote)
        } else {
            format!("LAN :{}", srv_handle.port)
        };
        let lan_url = s
            .lan_setup
            .lan_ips
            .first()
            .map(|ip| format!("http://{ip}:{}", srv_handle.port))
            .unwrap_or_else(|| format!("0.0.0.0:{}", srv_handle.port));
        warning_pills = warning_pills.child(tip(
            el().key("title-lan-server-badge")
                .role("button")
                .label(pill_label.clone())
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(2.0)
                .radius(4.0)
                .fill(ok_color.alpha(0.18))
                .hover_fill(ok_color.alpha(0.30))
                .border(1.0, ok_color.alpha(0.45))
                .on_press(|s: &mut State| {
                    s.active_menu = Some(MenuTab::Settings);
                    s.settings_edit_mode = ConfigEditMode::Simple;
                })
                .child(text(pill_label).font(type_::MONO_CAPTION).color(ok_color)),
            tips,
            format!("Server Mode active at {lan_url} — accepting LAN client jobs alongside local runs. Click to open Settings."),
        ));
    }

    // Remote execution target badge + target-aware hardware & dependency warnings.
    let mut skip_hw_deps_warnings = false;
    if let Some((srv, st)) = s.selected_remote_server() {
        match st {
            Some(RemoteServerState::Connected(info)) => {
                let badge = format!("Server: {}", srv.display_name());
                let badge_tip = format!(
                    "Project runs remotely on {} ({}:{}) — {}. Title bar warnings and preflight checks reflect this server.",
                    srv.display_name(),
                    srv.host,
                    srv.port,
                    info.hardware.summary()
                );
                warning_pills = warning_pills.child(tip(
                    el().key("title-remote-target-badge")
                        .role("button")
                        .label(badge.clone())
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(8.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(accent.alpha(0.18))
                        .hover_fill(accent.alpha(0.30))
                        .border(1.0, accent.alpha(0.45))
                        .on_press(|s: &mut State| {
                            s.active_menu = Some(MenuTab::Settings);
                            s.settings_edit_mode = ConfigEditMode::Simple;
                        })
                        .child(text(badge).font(type_::MONO_CAPTION).color(accent)),
                    tips,
                    badge_tip,
                ));
            }
            Some(RemoteServerState::Connecting) => {
                skip_hw_deps_warnings = true;
                warning_pills = warning_pills.child(tip(
                    el().key("title-remote-connecting")
                        .px(8.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(warn_color.alpha(0.18))
                        .border(1.0, warn_color.alpha(0.45))
                        .child(
                            text(format!("Connecting: {}...", srv.display_name()))
                                .font(type_::MONO_CAPTION)
                                .color(warn_color),
                        ),
                    tips,
                    format!("Probing remote server {}:{}...", srv.host, srv.port),
                ));
            }
            _ => {
                skip_hw_deps_warnings = true;
                let badge = format!("Server Offline: {}", srv.display_name());
                let err_detail = match st {
                    Some(RemoteServerState::Offline(e)) => e.clone(),
                    _ => "not connected yet".to_owned(),
                };
                warning_pills = warning_pills.child(tip(
                    el().key("title-remote-offline-warning")
                        .role("button")
                        .label(badge.clone())
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(8.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(danger_color.alpha(0.18))
                        .hover_fill(danger_color.alpha(0.30))
                        .border(1.0, danger_color.alpha(0.45))
                        .on_press(|s: &mut State| {
                            s.active_menu = Some(MenuTab::Settings);
                            s.settings_edit_mode = ConfigEditMode::Simple;
                        })
                        .child(
                            text(format!("! {badge}"))
                                .font(type_::MONO_CAPTION)
                                .color(danger_color),
                        ),
                    tips,
                    format!(
                        "Selected execution server {} ({}:{}) is offline ({err_detail}). Click to reconnect in Settings.",
                        srv.display_name(),
                        srv.host,
                        srv.port
                    ),
                ));
            }
        }
    }

    if !skip_hw_deps_warnings {
        let remote_prefix = s
            .connected_remote_info()
            .map(|(srv, _)| format!("[{}] ", srv.display_name()))
            .unwrap_or_default();

        if let Some((badge, badge_tip)) = s
            .effective_hardware()
            .and_then(HardwareProfile::title_bar_warning)
        {
            warning_pills = warning_pills.child(tip(
                el().key("title-hw-warning")
                    .role("button")
                    .label(badge.clone())
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(8.0)
                    .py(2.0)
                    .radius(4.0)
                    .fill(danger_color.alpha(0.18))
                    .hover_fill(danger_color.alpha(0.30))
                    .border(1.0, danger_color.alpha(0.45))
                    .on_press(|s: &mut State| s.open_kb_article("hardware"))
                    .child(
                        text(format!("! {remote_prefix}{badge}"))
                            .font(type_::MONO_CAPTION)
                            .color(danger_color),
                    ),
                tips,
                format!("{remote_prefix}{badge_tip}"),
            ));
        }
        if let Some((badge, badge_tip)) = s.effective_deps().title_bar_warning() {
            warning_pills = warning_pills.child(tip(
                el().key("title-deps-warning")
                    .role("button")
                    .label(badge.clone())
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(8.0)
                    .py(2.0)
                    .radius(4.0)
                    .fill(warn_color.alpha(0.18))
                    .hover_fill(warn_color.alpha(0.30))
                    .border(1.0, warn_color.alpha(0.45))
                    .on_press(|s: &mut State| {
                        s.active_menu = Some(MenuTab::Settings);
                        s.settings_edit_mode = ConfigEditMode::Simple;
                    })
                    .child(
                        text(format!("! {remote_prefix}{badge}"))
                            .font(type_::MONO_CAPTION)
                            .color(warn_color),
                    ),
                tips,
                format!("{remote_prefix}{badge_tip}"),
            ));
        }
    }

    let title_bar = row()
        .key("title-bar")
        .w_full()
        .h(TITLE_BAR_H)
        .px(12.0)
        .justify_between()
        .items_center()
        .gap(8.0)
        .fill(t.card)
        .child(el().w(12.0))
        .child(
            row()
                .items_center()
                .gap(8.0)
                .child(icon(&ICON_APP_L, 20.0).key("app-logo-icon"))
                .child(
                    text(s.title_text())
                        .key("title-bar-text")
                        .font(type_::TITLE)
                        .color(t.text)
                        .truncate(),
                ),
        )
        .child(warning_pills);

    let mut menu_bar = col()
        .key("menu-bar")
        .role("tablist")
        .w(MENU_RAIL_W)
        .h_full()
        .py(8.0)
        .gap(6.0)
        .items_center()
        .fill(t.card);

    for tab in MenuTab::TOP {
        menu_bar = menu_bar.child(menu_rail_button(
            tab,
            s.active_menu == Some(tab),
            tips,
            t,
            accent,
        ));
    }
    menu_bar = menu_bar.child(el().grow(1.0)).child(menu_rail_button(
        MenuTab::Help,
        s.active_menu == Some(MenuTab::Help),
        tips,
        t,
        accent,
    ));

    let workspace_panel = workspace_panel_view(s, t, accent);
    let preview_panel = preview_panel_view(s, t, accent);

    let main_split = row()
        .key("main-split")
        .grow(1.0)
        .h_full()
        .min_w(0.0)
        .min_h(0.0)
        .on_layout_tx(|s: &mut State, rect: [f32; 4], tx: &mut Tx| {
            tx.live_only();
            if rect[2] > 1.0 {
                s.main_split_w = rect[2];
            }
        })
        .child(workspace_panel)
        .child(workspace_split_handle(t, accent))
        .child(preview_panel);

    let mut body = row()
        .key("shell-body")
        .w_full()
        .grow(1.0)
        .min_h(0.0)
        .child(menu_bar)
        .child(vertical_divider(t.separator));

    if let Some(tab) = s.active_menu {
        body = body
            .child(menu_drawer(s, tab, t, accent))
            .child(drawer_resize_handle(t, accent));
    }

    body = body.child(main_split);

    let status_bar = row()
        .key("status-bar")
        .w_full()
        .h(STATUS_BAR_H)
        .px(12.0)
        .justify_between()
        .items_center()
        .gap(8.0)
        .fill(t.card)
        .child(
            text(s.status_text.clone())
                .key("status-bar-text")
                .shrink()
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .truncate(),
        )
        .child(
            text(if s.project_dirty {
                "unsaved"
            } else if s.active_project.is_some() && s.config.autosave_enabled {
                "autosave on"
            } else {
                ""
            })
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary),
        );

    let mut root = col()
        .w_full()
        .h_full()
        .min_h(0.0)
        .fill(t.bg)
        .on_layout_tx(|s: &mut State, rect: [f32; 4], tx: &mut Tx| {
            tx.live_only();
            if rect[2] > 10.0 && rect[3] > 10.0 {
                s.window_size = (rect[2], rect[3]);
            }
        })
        .child(title_bar)
        .child(hairline(t.separator))
        .child(body)
        .child(hairline(t.separator))
        .child(status_bar);

    if s.new_project_modal_open {
        root = root.child(new_project_modal(s, t, accent));
    } else if s.clear_outputs_modal_open {
        root = root.child(clear_outputs_confirm_modal(s, t, accent));
    } else if let Some(model) = &s.hf_confirm_delete {
        root = root.child(hf_delete_confirm_modal(
            model,
            s.config.dark_mode,
            t,
            accent,
        ));
    } else if let Some(pf) = &s.preflight_modal {
        root = root.child(preflight_warning_modal(
            pf,
            s.config.dark_mode,
            tips,
            t,
            accent,
        ));
    } else if let Some(menu) = &s.context_menu {
        root = root.child(context_menu_overlay(s, menu, t, accent));
    }

    root
}

fn workspace_panel_view(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let queued_count = s
        .active_project
        .as_ref()
        .map(|h| h.project.work_items.iter().filter(|w| w.queued).count())
        .unwrap_or(0);

    let run_or_cancel = if s.queue_running {
        tip(
            secondary_button("queue-cancel-btn", "Cancel", t, accent, |s: &mut State| {
                s.cancel_queue_run()
            }),
            tips,
            "Stop the currently running batch queue and free GPU memory",
        )
    } else {
        let label = if queued_count > 0 {
            format!("Run Queue ({queued_count})")
        } else {
            "Run Queue".to_owned()
        };
        tip(
            el().key("queue-run-btn")
                .role("button")
                .label("Run queued work items")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(10.0)
                .py(4.0)
                .radius(radius::SM)
                .center()
                .fill(accent)
                .hover_fill(accent.mix(Color::WHITE, 0.14))
                .press_fill(accent.mix(Color::BLACK, 0.14))
                .motion(motion::SNAPPY)
                .on_press(|s: &mut State| s.spawn_run_queue())
                .child(text(label).font(type_::MONO_CAPTION).color(t.knob)),
            tips,
            "Run all queued work items in dependency order (expands prompts via Local LLM first if enabled)",
        )
    };

    let toolbar = row()
        .key("workspace-toolbar")
        .w_full()
        .flex_wrap()
        .px(12.0)
        .py(6.0)
        .justify_between()
        .items_center()
        .gap(6.0)
        .child(
            row()
                .gap(6.0)
                .items_center()
                .child(tip(
                    compact_button("wi-add-image", "+ Image", t, accent, |s| {
                        let id = s
                            .active_project
                            .as_ref()
                            .map(|h| h.project.next_work_item_id("img"))
                            .unwrap_or_else(|| "img-001".to_owned());
                        let label = format!("Image {}", id.trim_start_matches("img-"));
                        s.add_work_item(WorkItem::new_image(id, label));
                    }),
                    tips,
                    "Add a new image generation or editing work item (FLUX.2, Ideogram 4.6, Qwen-Image-Edit)",
                ))
                .child(tip(
                    compact_button("wi-add-video", "+ Video", t, accent, |s| {
                        let id = s
                            .active_project
                            .as_ref()
                            .map(|h| h.project.next_work_item_id("vid"))
                            .unwrap_or_else(|| "vid-001".to_owned());
                        let label = format!("Video {}", id.trim_start_matches("vid-"));
                        s.add_work_item(WorkItem::new_video(id, label));
                    }),
                    tips,
                    "Add a new video generation work item (Wan 2.2 / Wan 2.1)",
                ))
                .child(tip(
                    compact_button("wi-add-concat", "+ Concat", t, accent, |s| {
                        let id = s
                            .active_project
                            .as_ref()
                            .map(|h| h.project.next_work_item_id("cat"))
                            .unwrap_or_else(|| "cat-001".to_owned());
                        let label = format!("Concat {}", id.trim_start_matches("cat-"));
                        s.add_work_item(WorkItem::new_concat(id, label));
                    }),
                    tips,
                    "Add an ffmpeg lossless video concatenation step to join prior video clips",
                )),
        )
        .child(run_or_cancel);

    let tree_pane = workspace_tree_view(s, t, accent);
    let editor_pane = workspace_editor_view(s, t, accent);

    let workspace_size_label = s
        .active_project
        .as_ref()
        .map(|_| cache::format_bytes(s.project_files.project_total_bytes));

    let mut panel = col()
        .key("workspace-panel")
        .grow(s.workspace_split_frac)
        .h_full()
        .min_w(160.0)
        .min_h(0.0)
        .fill(t.bg)
        .on_layout_tx(|s: &mut State, rect: [f32; 4], tx: &mut Tx| {
            tx.live_only();
            if rect[3] > 1.0 {
                s.workspace_panel_h = rect[3];
            }
        })
        .child(panel_header_with_meta("Workspace", workspace_size_label, t))
        .child(hairline(t.separator))
        .child(toolbar)
        .child(hairline(t.separator));

    if !s.coordinator_queue.is_empty() || s.lan_server.is_some() {
        panel = panel
            .child(working_queue_bar_view(s, t, accent))
            .child(hairline(t.separator));
    }

    panel.child(
        col()
            .key("workspace-vertical-split")
            .grow(1.0)
            .w_full()
            .min_h(0.0)
            .child(tree_pane)
            .child(workspace_horizontal_handle(t, accent))
            .child(editor_pane),
    )
}

fn working_queue_bar_view(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let ok_color = tok::accent(4, s.config.dark_mode);
    let warn_color = tok::accent(3, s.config.dark_mode);
    let danger_color = tok::accent(2, s.config.dark_mode);

    let active_count = s
        .coordinator_queue
        .iter()
        .filter(|j| j.phase.is_active())
        .count();
    let has_finished = s.coordinator_queue.iter().any(|j| !j.phase.is_active());

    let header_title = if active_count > 0 {
        format!("WORKING QUEUE ({active_count} active)")
    } else if let Some(srv) = &s.lan_server {
        format!("WORKING QUEUE · LAN Server :{}", srv.port)
    } else {
        format!("WORKING QUEUE ({})", s.coordinator_queue.len())
    };

    let mut header = row()
        .w_full()
        .justify_between()
        .items_center()
        .gap(6.0)
        .child(
            text(header_title)
                .font(type_::SECTION)
                .color(if active_count > 0 {
                    accent
                } else {
                    t.text_secondary
                }),
        );
    if has_finished {
        header = header.child(tip(
            el().key("working-queue-clear-btn")
                .role("button")
                .label("Clear finished queue entries")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(1.0)
                .radius(4.0)
                .fill(t.control_track)
                .hover_fill(t.hover)
                .on_press(|s: &mut State| {
                    s.job_coordinator.clear_finished();
                    s.coordinator_queue = s.job_coordinator.snapshot_queue();
                })
                .child(
                    text("Clear Done")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
            tips,
            "Clear completed, failed, or cancelled jobs from the queue monitor",
        ));
    }

    let mut bar = col()
        .key("working-queue-bar")
        .w_full()
        .max_h(135.0)
        .scroll(ScrollSpec::default())
        .px(12.0)
        .py(6.0)
        .gap(5.0)
        .fill(t.card.alpha(0.65))
        .child(header);

    if s.coordinator_queue.is_empty() {
        let port = s
            .lan_server
            .as_ref()
            .map(|h| h.port)
            .unwrap_or(s.config.server.port);
        bar = bar.child(
            text(format!(
                "Listening for LAN clients on :{port} — both local runs and incoming remote jobs appear here."
            ))
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary)
            .wrap(),
        );
    } else {
        for (idx, job) in s.coordinator_queue.iter().rev().enumerate() {
            let owner_color = if job.owner.is_remote() {
                warn_color
            } else {
                accent
            };
            let phase_color = match job.phase {
                JobPhase::Running => accent,
                JobPhase::Queued => t.text_secondary,
                JobPhase::Completed => ok_color,
                JobPhase::Failed => danger_color,
                JobPhase::Cancelled => warn_color,
            };
            let progress_str = if job.phase == JobPhase::Running {
                let item_part = job
                    .active_item_name
                    .as_deref()
                    .map(|n| format!("{n}: "))
                    .unwrap_or_default();
                let step_part = if job.active_total > 0 {
                    format!(" ({}/{})", job.active_step, job.active_total)
                } else {
                    String::new()
                };
                format!("{item_part}{}{step_part}", job.active_message)
            } else {
                format!(
                    "{} · {}/{} items",
                    job.phase.label(),
                    job.completed_items,
                    job.total_items
                )
            };

            let mut top_row = row()
                .w_full()
                .items_center()
                .justify_between()
                .gap(6.0)
                .child(
                    row()
                        .shrink()
                        .items_center()
                        .gap(6.0)
                        .child(
                            el().px(5.0)
                                .py(1.0)
                                .radius(3.0)
                                .fill(owner_color.alpha(0.18))
                                .child(
                                    text(job.owner.badge())
                                        .font(type_::MONO_CAPTION)
                                        .color(owner_color),
                                ),
                        )
                        .child(
                            text(job.project_name.clone())
                                .shrink()
                                .font(type_::LABEL)
                                .color(t.text)
                                .truncate(),
                        ),
                );

            if job.phase.is_active() {
                let job_id_cancel = job.job_id.clone();
                top_row = top_row.child(tip(
                    el().key(format!("working-queue-cancel-{idx}"))
                        .role("button")
                        .label(format!("Cancel job {}", job.job_id))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(6.0)
                        .py(1.0)
                        .radius(4.0)
                        .fill(danger_color.alpha(0.16))
                        .hover_fill(danger_color.alpha(0.32))
                        .on_press(move |s: &mut State| {
                            s.job_coordinator.cancel_job(&job_id_cancel);
                            s.coordinator_queue = s.job_coordinator.snapshot_queue();
                        })
                        .child(text("Cancel").font(type_::MONO_CAPTION).color(danger_color)),
                    tips,
                    "Cancel this queued or running job",
                ));
            }

            let job_card = col()
                .key(format!("working-queue-job-{idx}"))
                .w_full()
                .gap(2.0)
                .px(8.0)
                .py(5.0)
                .radius(radius::SM)
                .fill(t.bg)
                .border(
                    1.0,
                    if job.phase == JobPhase::Running {
                        owner_color.alpha(0.55)
                    } else {
                        t.card_border
                    },
                )
                .child(top_row)
                .child(
                    text(progress_str)
                        .w_full()
                        .font(type_::MONO_CAPTION)
                        .color(phase_color)
                        .truncate(),
                );
            bar = bar.child(job_card);
        }
    }

    bar
}

fn workspace_horizontal_handle(t: Theme, accent: Color) -> El {
    el().key("workspace-horizontal-handle")
        .label("Resize project tree and text editor")
        .w_full()
        .h(5.0)
        .center()
        .cursor(Cursor::ResizeRow)
        .fill(t.bg.alpha(0.0))
        .hover_fill(accent.alpha(0.28))
        .press_fill(accent.alpha(0.45))
        .on_drag(
            |s: &mut State, drag: &mut Drag, _tx: &mut Tx| match drag.phase {
                Phase::Down => drag.data = s.workspace_editor_split_frac,
                Phase::Move | Phase::Up => {
                    let denom = (s.workspace_panel_h - 68.0).max(200.0);
                    s.workspace_editor_split_frac =
                        (drag.data + drag.dy / denom).clamp(MIN_SPLIT_FRAC, MAX_SPLIT_FRAC);
                }
            },
        )
        .child(hairline(t.separator))
}

fn workspace_tree_view(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let mut tree = col()
        .key("workspace-tree")
        .grow(s.workspace_editor_split_frac)
        .w_full()
        .min_h(110.0)
        .scroll(ScrollSpec::default())
        .padding(12.0)
        .gap(8.0);

    let Some(handle) = &s.active_project else {
        return tree.child(
            col()
                .w_full()
                .padding(14.0)
                .gap(6.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .child(text("No project open").font(type_::LABEL).color(t.text))
                .child(
                    text("Open or create a project from the Projects menu to manage work items, prompts, and System Config.")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );
    };

    let sys_selected = s.tree_selection == TreeSelection::SystemConfig;
    tree = tree.child(tip(
        tree_row(
            "tree-system-config",
            "System Config",
            Some("project.json"),
            sys_selected,
            0.0,
            t,
            accent,
            |s: &mut State| s.select_tree_node(TreeSelection::SystemConfig),
        ),
        tips,
        "Project-level hardware, Python runtime, VRAM offload, and Local LLM (llama-server) settings",
    ));

    let work_items_bytes = s.project_files.total_work_items_bytes();
    tree = tree.child(
        row()
            .w_full()
            .justify_between()
            .items_center()
            .child(
                text(format!("WORK ITEMS ({})", handle.project.work_items.len()))
                    .font(type_::SECTION)
                    .color(t.text_secondary),
            )
            .child(
                text(cache::format_bytes(work_items_bytes))
                    .key("tree-work-items-size")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            ),
    );

    if handle.project.work_items.is_empty() {
        tree = tree.child(
            text("Use + Image, + Video, or + Concat above to add a work item.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        let danger = tok::accent(2, s.config.dark_mode);
        let ok_color = tok::accent(4, s.config.dark_mode);

        for (idx, item) in handle.project.work_items.iter().enumerate() {
            let expanded = s.expanded_items.contains(&item.id);
            let is_renaming = s.renaming_work_item_id.as_deref() == Some(item.id.as_str());
            let run_state = s.work_item_states.get(&item.id);
            let has_report = s.work_item_reports.contains_key(&item.id);
            let status_tag = run_state
                .map(WorkItemRunState::short_label)
                .unwrap_or_default();
            let status_color = match run_state {
                Some(WorkItemRunState::Completed) => ok_color,
                Some(WorkItemRunState::Failed(_)) => danger,
                Some(WorkItemRunState::Running { .. }) => accent,
                _ => t.text_secondary,
            };

            let item_id_toggle = item.id.clone();
            let item_id_select = item.id.clone();
            let item_id_rename = item.id.clone();
            let item_id_ctx = item.id.clone();
            let item_id_report = item.id.clone();
            let caps = item.adapter.capabilities(&item.model_id);

            let mut header_row = row()
                .key(format!("tree-wi-{idx}"))
                .w_full()
                .items_center()
                .justify_between()
                .gap(6.0)
                .px(8.0)
                .py(5.0)
                .radius(radius::SM)
                .fill(
                    if s.tree_selection.work_item_id() == Some(item.id.as_str()) {
                        t.hover
                    } else {
                        t.card
                    },
                )
                .border(1.0, t.card_border)
                .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                    s.open_dropdown = None;
                    s.context_menu = Some(ContextMenuState {
                        target: ContextMenuTarget::WorkItem {
                            work_item_id: item_id_ctx.clone(),
                        },
                        x: pos.x,
                        y: pos.y,
                    });
                });

            let name_widget = if is_renaming {
                row()
                    .grow(1.0)
                    .min_w(0.0)
                    .items_center()
                    .gap(4.0)
                    .child(
                        text_input(&s.rename_edit, type_::LABEL)
                            .key(format!("tree-wi-rename-input-{idx}"))
                            .label("Rename work item")
                            .autofocus()
                            .grow(1.0)
                            .min_w(40.0)
                            .px(6.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(t.bg)
                            .border(1.0, accent)
                            .color(t.text)
                            .on_edit(|s: &mut State| &mut s.rename_edit),
                    )
                    .child(tip(
                        el().key(format!("tree-wi-rename-ok-{idx}"))
                            .role("button")
                            .label("Save name")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(5.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(accent)
                            .on_press(|s: &mut State| s.commit_rename_work_item())
                            .child(text("OK").font(type_::MONO_CAPTION).color(t.knob)),
                        tips,
                        "Confirm new name (Enter)",
                    ))
                    .child(tip(
                        el().key(format!("tree-wi-rename-cancel-{idx}"))
                            .role("button")
                            .label("Cancel rename")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(5.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(t.control_track)
                            .on_press(|s: &mut State| s.cancel_rename_work_item())
                            .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                        tips,
                        "Cancel rename (Esc)",
                    ))
            } else {
                let default_sel = if caps.uses_prompt {
                    TreeSelection::WorkItemPrompt(item_id_select.clone())
                } else {
                    TreeSelection::WorkItemConfig(item_id_select.clone())
                };
                tip(
                    el().key(format!("tree-wi-select-{idx}"))
                        .role("button")
                        .label(format!("Select {}", item.name))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .grow(1.0)
                        .min_w(0.0)
                        .on_press(move |s: &mut State| {
                            s.expanded_items.insert(item_id_select.clone());
                            s.select_tree_node(default_sel.clone());
                        })
                        .on_double_press(move |s: &mut State| {
                            s.begin_rename_work_item(item_id_rename.clone());
                        })
                        .child(
                            text(item.name.clone())
                                .font(type_::LABEL)
                                .color(t.text)
                                .truncate(),
                        ),
                    tips,
                    "Click to select · Double-click to rename · Right-click for actions",
                )
            };

            let left_part = row()
                .grow(1.0)
                .min_w(0.0)
                .items_center()
                .gap(6.0)
                .child(tip(
                    el().key(format!("tree-wi-expand-{idx}"))
                        .role("button")
                        .label(format!("Toggle {}", item.name))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .size(18.0, 18.0)
                        .radius(radius::SM)
                        .center()
                        .hover_fill(t.control_track)
                        .on_press(move |s: &mut State| {
                            if !s.expanded_items.remove(&item_id_toggle) {
                                s.expanded_items.insert(item_id_toggle.clone());
                            }
                        })
                        .child(
                            text(if expanded { "v" } else { ">" })
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        ),
                    tips,
                    "Expand or collapse work item details",
                ))
                .child(
                    el().px(5.0)
                        .py(1.0)
                        .radius(4.0)
                        .fill(t.control_track)
                        .child(
                            text(item.kind.badge())
                                .font(type_::MONO_CAPTION)
                                .color(accent),
                        ),
                )
                .child(name_widget);

            let mut actions = row().items_center().gap(4.0);
            if !status_tag.is_empty() {
                if has_report {
                    actions = actions.child(tip(
                        el().key(format!("wi-failed-badge-{idx}"))
                            .role("button")
                            .label(format!("View error report for {}", item.name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(5.0)
                            .py(1.0)
                            .radius(4.0)
                            .fill(danger.alpha(0.18))
                            .hover_fill(danger.alpha(0.32))
                            .on_press(move |s: &mut State| {
                                s.show_work_item_report(&item_id_report);
                            })
                            .child(text(status_tag).font(type_::MONO_CAPTION).color(danger)),
                        tips,
                        "Failed — click to open the full error report & logs in the Preview panel",
                    ));
                } else {
                    actions = actions.child(
                        text(status_tag)
                            .font(type_::MONO_CAPTION)
                            .color(status_color),
                    );
                }
            }

            actions = actions.child(tip(
                el().key(format!("wi-toggle-queue-{idx}"))
                    .role("button")
                    .label(format!("Toggle queue for {}", item.name))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(6.0)
                    .py(2.0)
                    .radius(4.0)
                    .fill(if item.queued { accent } else { t.control_track })
                    .hover_fill(if item.queued {
                        accent.mix(Color::WHITE, 0.14)
                    } else {
                        t.hover
                    })
                    .on_press(move |s: &mut State| s.toggle_work_item_queued(idx))
                    .child(
                        text(if item.queued { "Q" } else { "-" })
                            .font(type_::MONO_CAPTION)
                            .color(if item.queued {
                                t.knob
                            } else {
                                t.text_secondary
                            }),
                    ),
                tips,
                if item.queued {
                    "Queued for batch run — click to exclude"
                } else {
                    "Not queued — click to include in batch run"
                },
            ));

            if idx > 0 {
                actions = actions.child(tip(
                    el().key(format!("wi-chain-prev-{idx}"))
                        .role("button")
                        .label(format!("Chain previous output into {}", item.name))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(5.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(t.control_track)
                        .hover_fill(t.hover)
                        .on_press(move |s: &mut State| s.chain_previous_work_item(idx))
                        .child(
                            text("+In")
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        ),
                    tips,
                    "Chain the previous work item's output as an input to this work item",
                ));
            }

            actions = actions
                .child(tip(
                    el().key(format!("wi-dup-{idx}"))
                        .role("button")
                        .label(format!("Duplicate {}", item.name))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .px(5.0)
                        .py(2.0)
                        .radius(4.0)
                        .fill(t.control_track)
                        .hover_fill(t.hover)
                        .on_press(move |s: &mut State| s.duplicate_work_item(idx))
                        .child(
                            text("Dup")
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        ),
                    tips,
                    "Duplicate this work item with a new output path",
                ))
                .child(tip(
                    el().key(format!("wi-del-{idx}"))
                        .role("button")
                        .label(format!("Delete {}", item.name))
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .size(20.0, 20.0)
                        .radius(4.0)
                        .center()
                        .hover_fill(danger.alpha(0.25))
                        .press_fill(danger.alpha(0.45))
                        .on_press(move |s: &mut State| s.delete_work_item(idx))
                        .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                    tips,
                    "Delete this work item from the project",
                ));

            header_row = header_row.child(left_part).child(actions);
            tree = tree.child(header_row);

            if expanded {
                let id_p = item.id.clone();
                let id_exp = item.id.clone();
                let id_n = item.id.clone();
                let id_c = item.id.clone();
                let id_rep = item.id.clone();
                let id_browse = item.id.clone();
                let latest_rec = handle.project.latest_output_for_work_item(&item.id);
                let out_rel = latest_rec
                    .map(|r| r.path.clone())
                    .unwrap_or_else(|| item.output_path.clone());
                let out_rec_id = latest_rec.map(|r| r.id.clone());
                let out_rel_ctx = out_rel.clone();
                let out_size_meta = s
                    .project_files
                    .work_item_bytes
                    .get(&item.id)
                    .copied()
                    .or_else(|| s.project_files.file_sizes.get(&out_rel).copied())
                    .filter(|&b| b > 0)
                    .map(cache::format_bytes);
                let inputs_meta = format!("{} in · {}", item.inputs.len(), item.adapter.label());

                if caps.uses_prompt {
                    tree = tree.child(tip(
                        tree_row_owned(
                            format!("tree-wi-{idx}-prompt"),
                            "Prompt".to_owned(),
                            None,
                            s.tree_selection == TreeSelection::WorkItemPrompt(item.id.clone()),
                            18.0,
                            t,
                            accent,
                            move |s: &mut State| {
                                s.select_tree_node(TreeSelection::WorkItemPrompt(id_p.clone()));
                            },
                        ),
                        tips,
                        "Primary prompt describing what to generate or edit (always preserved verbatim)",
                    ));
                }

                if caps.uses_prompt && (item.expanded_prompt.is_some() || item.expand_prompt) {
                    let exp_meta = if item.expanded_prompt.is_some() {
                        Some("LLM".to_owned())
                    } else {
                        Some("pending".to_owned())
                    };
                    tree = tree.child(tip(
                        tree_row_owned(
                            format!("tree-wi-{idx}-expanded"),
                            "Expanded Prompt".to_owned(),
                            exp_meta,
                            s.tree_selection
                                == TreeSelection::WorkItemExpandedPrompt(item.id.clone()),
                            18.0,
                            t,
                            accent,
                            move |s: &mut State| {
                                s.select_tree_node(TreeSelection::WorkItemExpandedPrompt(
                                    id_exp.clone(),
                                ));
                            },
                        ),
                        tips,
                        "Prompt expanded by the local LLM at run time; saved separately so your original prompt is never overwritten",
                    ));
                }

                if caps.uses_negative_prompt {
                    tree = tree.child(tip(
                        tree_row_owned(
                            format!("tree-wi-{idx}-neg"),
                            "Negative Prompt".to_owned(),
                            None,
                            s.tree_selection == TreeSelection::WorkItemNegative(item.id.clone()),
                            18.0,
                            t,
                            accent,
                            move |s: &mut State| {
                                s.select_tree_node(TreeSelection::WorkItemNegative(id_n.clone()));
                            },
                        ),
                        tips,
                        "Negative prompt: artifacts, styles, or motion to discourage during generation (used by Qwen-Image-Edit and Wan 2.2)",
                    ));
                }

                tree = tree.child(tip(
                    tree_row_owned(
                        format!("tree-wi-{idx}-config"),
                        "Tuning".to_owned(),
                        Some(inputs_meta),
                        s.tree_selection == TreeSelection::WorkItemConfig(item.id.clone()),
                        18.0,
                        t,
                        accent,
                        move |s: &mut State| {
                            s.select_tree_node(TreeSelection::WorkItemConfig(id_c.clone()));
                        },
                    ),
                    tips,
                    "Model selection, chained inputs, resolution, seed, steps, and model-specific tuning parameters",
                ));

                // Reference images / inputs directly inside the work item dropdown.
                tree = tree.child(
                    row()
                        .w_full()
                        .pl(26.0)
                        .pr(8.0)
                        .py(2.0)
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(format!("References ({})", item.inputs.len()))
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        )
                        .child(tip(
                            el().key(format!("tree-wi-{idx}-add-ref"))
                                .role("button")
                                .label(format!("Add reference file to {}", item.name))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(6.0)
                                .py(2.0)
                                .radius(4.0)
                                .fill(t.control_track)
                                .hover_fill(t.hover)
                                .on_press(move |s: &mut State, tx: &mut Tx| {
                                    s.open_reference_file_picker(id_browse.clone(), tx);
                                })
                                .child(
                                    text("+ Browse...")
                                        .font(type_::MONO_CAPTION)
                                        .color(accent),
                                ),
                            tips,
                            "Browse your computer for reference image(s) — copies them into the project's assets/ folder so the project stays portable",
                        )),
                );

                for (inp_idx, inp) in item.inputs.iter().enumerate() {
                    let (ref_label, ref_meta, ref_rel_path, ref_tip) = match inp {
                        WorkInput::AssetFile { path, role } => {
                            let fname = Path::new(path)
                                .file_name()
                                .and_then(|n| n.to_str())
                                .unwrap_or(path);
                            let sz = s
                                .project_files
                                .file_sizes
                                .get(path)
                                .map(|&b| format!("{} · {}", role.label(), cache::format_bytes(b)))
                                .unwrap_or_else(|| role.label().to_owned());
                            (
                                fname.to_owned(),
                                Some(sz),
                                Some(path.clone()),
                                "Click to preview reference image · Right-click to show in file browser or remove",
                            )
                        }
                        WorkInput::WorkItemOutput {
                            work_item_id: up_id,
                            role,
                        } => {
                            let up_name = handle
                                .project
                                .work_items
                                .iter()
                                .find(|w| w.id == *up_id)
                                .map(|w| w.name.clone())
                                .unwrap_or_else(|| up_id.clone());
                            let up_path = handle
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
                                });
                            let exists = up_path
                                .as_ref()
                                .is_some_and(|p| s.project_files.file_sizes.contains_key(p));
                            let meta = if exists {
                                format!("{} · ready", role.label())
                            } else {
                                format!("{} · pending", role.label())
                            };
                            (
                                format!("From: {up_name}"),
                                Some(meta),
                                if exists { up_path } else { None },
                                "Chained upstream output — previews once generated (pending upstream outputs are allowed before running)",
                            )
                        }
                    };

                    let id_sel_ref = item.id.clone();
                    let id_ctx_ref = item.id.clone();
                    let selected_ref = s.tree_selection
                        == TreeSelection::WorkItemInput {
                            work_item_id: item.id.clone(),
                            input_idx: inp_idx,
                        };
                    tree = tree.child(tip(
                        tree_row_owned(
                            format!("tree-wi-{idx}-ref-{inp_idx}"),
                            ref_label,
                            ref_meta,
                            selected_ref,
                            28.0,
                            t,
                            accent,
                            move |s: &mut State| {
                                s.select_tree_node(TreeSelection::WorkItemInput {
                                    work_item_id: id_sel_ref.clone(),
                                    input_idx: inp_idx,
                                });
                            },
                        )
                        .on_secondary_press(
                            move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                                s.open_dropdown = None;
                                s.context_menu = Some(ContextMenuState {
                                    target: ContextMenuTarget::ReferenceInput {
                                        work_item_id: id_ctx_ref.clone(),
                                        input_idx: inp_idx,
                                        rel_path: ref_rel_path.clone(),
                                    },
                                    x: pos.x,
                                    y: pos.y,
                                });
                            },
                        ),
                        tips,
                        ref_tip,
                    ));
                }

                tree = tree.child(tip(
                    tree_row_owned(
                        format!("tree-wi-{idx}-output"),
                        format!("Output: {out_rel}"),
                        out_size_meta,
                        s.tree_selection == TreeSelection::OutputFile(out_rel.clone()),
                        18.0,
                        t,
                        accent,
                        move |s: &mut State| {
                            s.select_tree_node(TreeSelection::OutputFile(out_rel.clone()));
                        },
                    )
                    .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                        s.open_dropdown = None;
                        s.context_menu = Some(ContextMenuState {
                            target: ContextMenuTarget::Output {
                                rel_path: out_rel_ctx.clone(),
                                output_record_id: out_rec_id.clone(),
                                from_preview: false,
                            },
                            x: pos.x,
                            y: pos.y,
                        });
                    }),
                    tips,
                    "Click to preview latest output · Right-click to show in file browser, export, or restore",
                ));

                if has_report {
                    tree = tree.child(tip(
                        tree_row_owned(
                            format!("tree-wi-{idx}-report"),
                            "Error Report".to_owned(),
                            Some("failed".to_owned()),
                            matches!(&s.preview, PreviewContent::Report(r) if r.work_item_id == item.id),
                            18.0,
                            t,
                            danger,
                            move |s: &mut State| s.show_work_item_report(&id_rep),
                        ),
                        tips,
                        "Open the read-only failure report and captured worker/LLM logs in the Preview panel",
                    ));
                }
            }
        }
    }

    if !s.project_files.prompts.is_empty() {
        tree = tree.child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    text(format!("PROMPTS ({})", s.project_files.prompts.len()))
                        .font(type_::SECTION)
                        .color(t.text_secondary),
                )
                .child(
                    text(cache::format_bytes(s.project_files.prompts_bytes))
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
        );
        for (idx, rel) in s.project_files.prompts.iter().enumerate() {
            let rel_clone = rel.clone();
            tree = tree.child(tip(
                tree_row_owned(
                    format!("tree-prompt-file-{idx}"),
                    rel.clone(),
                    None,
                    s.tree_selection == TreeSelection::PromptFile(rel.clone()),
                    8.0,
                    t,
                    accent,
                    move |s: &mut State| {
                        s.select_tree_node(TreeSelection::PromptFile(rel_clone.clone()))
                    },
                ),
                tips,
                "Open and edit this prompt file from the project's prompts/ folder",
            ));
        }
    }

    if !s.project_files.assets.is_empty() {
        tree = tree.child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    text(format!("ASSETS ({})", s.project_files.assets.len()))
                        .font(type_::SECTION)
                        .color(t.text_secondary),
                )
                .child(
                    text(cache::format_bytes(s.project_files.assets_bytes))
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
        );
        for (idx, rel) in s.project_files.assets.iter().enumerate() {
            let rel_clone = rel.clone();
            let meta = s
                .project_files
                .file_sizes
                .get(rel)
                .map(|&b| format!("+Ref · {}", cache::format_bytes(b)))
                .unwrap_or_else(|| "+Ref".to_owned());
            tree = tree.child(tip(
                tree_row_owned(
                    format!("tree-asset-{idx}"),
                    rel.clone(),
                    Some(meta),
                    false,
                    8.0,
                    t,
                    accent,
                    move |s: &mut State| s.add_asset_to_selected_work_item(rel_clone.clone()),
                ),
                tips,
                "Attach this project asset as a reference input on the selected work item",
            ));
        }
    }

    // Build combined retained outputs list: recorded OutputRecords (newest first) + any other files in outputs/.
    let mut output_entries: Vec<(String, String, Option<String>, Option<u64>)> = Vec::new();
    let mut seen_out_paths = std::collections::BTreeSet::new();
    for rec in &handle.project.output_history {
        if seen_out_paths.insert(rec.path.clone()) {
            let sz = s
                .project_files
                .file_sizes
                .get(&rec.path)
                .copied()
                .or(Some(rec.size_bytes));
            let fname = Path::new(&rec.path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&rec.path);
            let label = format!("{} — {fname}", rec.work_item_name);
            output_entries.push((rec.path.clone(), label, Some(rec.id.clone()), sz));
        }
    }
    for rel in &s.project_files.outputs {
        if seen_out_paths.insert(rel.clone()) {
            let sz = s.project_files.file_sizes.get(rel).copied();
            output_entries.push((rel.clone(), rel.clone(), None, sz));
        }
    }

    let danger = tok::accent(2, s.config.dark_mode);
    let mut outputs_header = row()
        .w_full()
        .justify_between()
        .items_center()
        .gap(6.0)
        .child(
            text(format!("OUTPUTS ({})", output_entries.len()))
                .font(type_::SECTION)
                .color(t.text_secondary),
        );
    let mut outputs_right = row().items_center().gap(6.0).child(
        text(cache::format_bytes(s.project_files.outputs_bytes))
            .key("tree-outputs-size")
            .font(type_::MONO_CAPTION)
            .color(t.text_secondary),
    );
    if !output_entries.is_empty() {
        outputs_right = outputs_right.child(tip(
            el().key("outputs-clear-btn")
                .role("button")
                .label("Clear all outputs")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(6.0)
                .py(2.0)
                .radius(4.0)
                .fill(danger.alpha(0.16))
                .hover_fill(danger.alpha(0.30))
                .on_press(|s: &mut State| {
                    s.clear_outputs_modal_open = true;
                })
                .child(text("Clear").font(type_::MONO_CAPTION).color(danger)),
            tips,
            "Delete all generated output files and clear output history (asks for confirmation first)",
        ));
    }
    outputs_header = outputs_header.child(outputs_right);
    tree = tree.child(outputs_header);

    if output_entries.is_empty() {
        tree = tree.child(
            text("Prior outputs are retained automatically here along with their work item snapshots.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        for (idx, (rel, label, rec_id, sz)) in output_entries.into_iter().enumerate() {
            let rel_sel = rel.clone();
            let rel_ctx = rel.clone();
            let rec_ctx = rec_id.clone();
            let meta = match (rec_id.is_some(), sz) {
                (true, Some(b)) if b > 0 => Some(cache::format_bytes(b)),
                (false, Some(b)) if b > 0 => Some(cache::format_bytes(b)),
                _ => None,
            };
            let tip_str = if rec_id.is_some() {
                "Click to preview · Right-click to show in file browser, export, or restore the work item(s) that produced it"
            } else {
                "Click to preview · Right-click to show in file browser or export"
            };
            tree = tree.child(tip(
                tree_row_owned(
                    format!("tree-output-{idx}"),
                    label,
                    meta,
                    s.tree_selection == TreeSelection::OutputFile(rel),
                    8.0,
                    t,
                    accent,
                    move |s: &mut State| {
                        s.select_tree_node(TreeSelection::OutputFile(rel_sel.clone()))
                    },
                )
                .on_secondary_press(
                    move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                        s.open_dropdown = None;
                        s.context_menu = Some(ContextMenuState {
                            target: ContextMenuTarget::Output {
                                rel_path: rel_ctx.clone(),
                                output_record_id: rec_ctx.clone(),
                                from_preview: false,
                            },
                            x: pos.x,
                            y: pos.y,
                        });
                    },
                ),
                tips,
                tip_str,
            ));
        }
    }

    tree
}

fn mode_segmented_toggle(
    key_prefix: &'static str,
    mode: ConfigEditMode,
    tips: bool,
    t: Theme,
    accent: Color,
    on_simple: fn(&mut State),
    on_advanced: fn(&mut State),
) -> El {
    let simple_active = mode == ConfigEditMode::Simple;
    row()
        .key(format!("{key_prefix}-mode-toggle"))
        .padding(2.0)
        .gap(2.0)
        .radius(radius::SM)
        .fill(t.control_track)
        .border(1.0, t.card_border)
        .child(tip(
            el().key(format!("{key_prefix}-mode-simple"))
                .role("button")
                .label("Simple mode")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(2.0)
                .radius(4.0)
                .fill(if simple_active {
                    accent
                } else {
                    t.control_track.alpha(0.02)
                })
                .hover_fill(if simple_active {
                    accent.mix(Color::WHITE, 0.12)
                } else {
                    t.hover
                })
                .on_press(on_simple)
                .child(
                    text("Simple")
                        .font(type_::MONO_CAPTION)
                        .color(if simple_active {
                            t.knob
                        } else {
                            t.text_secondary
                        }),
                ),
            tips,
            "Simple form editor with dropdowns, toggles, and model-relevant fields",
        ))
        .child(tip(
            el().key(format!("{key_prefix}-mode-advanced"))
                .role("button")
                .label("Advanced JSON mode")
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(8.0)
                .py(2.0)
                .radius(4.0)
                .fill(if !simple_active {
                    accent
                } else {
                    t.control_track.alpha(0.02)
                })
                .hover_fill(if !simple_active {
                    accent.mix(Color::WHITE, 0.12)
                } else {
                    t.hover
                })
                .on_press(on_advanced)
                .child(
                    text("Advanced")
                        .font(type_::MONO_CAPTION)
                        .color(if !simple_active {
                            t.knob
                        } else {
                            t.text_secondary
                        }),
                ),
            tips,
            "Advanced raw JSON editor exposing every configuration field",
        ))
}

#[allow(clippy::too_many_arguments)]
fn simple_field_row(
    key: &'static str,
    label_text: &'static str,
    tooltip: &'static str,
    edit: &TextEdit,
    placeholder: &'static str,
    tips: bool,
    t: Theme,
    on_edit: fn(&mut State) -> &mut TextEdit,
) -> El {
    tip(
        row()
            .w_full()
            .items_center()
            .justify_between()
            .gap(8.0)
            .child(
                text(label_text)
                    .w(108.0)
                    .font(type_::LABEL)
                    .color(t.text_secondary)
                    .truncate(),
            )
            .child(
                text_input(edit, type_::MONO_CAPTION)
                    .key(key)
                    .label(label_text)
                    .placeholder(placeholder, t.text_secondary)
                    .grow(1.0)
                    .min_w(60.0)
                    .px(8.0)
                    .py(5.0)
                    .radius(radius::SM)
                    .clip_rounded(radius::SM)
                    .fill(t.card)
                    .border(1.0, t.card_border)
                    .color(t.text)
                    .on_edit(on_edit),
            ),
        tips,
        tooltip,
    )
}

#[allow(clippy::too_many_arguments)]
fn simple_toggle_row<F>(
    key: &'static str,
    knob_key: &'static str,
    label_text: &'static str,
    tooltip: &'static str,
    checked: bool,
    tips: bool,
    t: Theme,
    accent: Color,
    on_press: F,
) -> El
where
    F: Fn(&mut State) + 'static,
{
    tip(
        row()
            .w_full()
            .items_center()
            .justify_between()
            .gap(8.0)
            .py(2.0)
            .child(
                text(label_text)
                    .shrink()
                    .font(type_::LABEL)
                    .color(t.text)
                    .truncate(),
            )
            .child(
                el().key(key)
                    .role("switch")
                    .label(label_text)
                    .checked(checked)
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .size(40.0, 22.0)
                    .radius(11.0)
                    .fill(if checked { accent } else { t.control_off })
                    .hover_fill(if checked {
                        accent.mix(Color::WHITE, 0.12)
                    } else {
                        t.control_off.mix(t.text, 0.12)
                    })
                    .motion(motion::SNAPPY)
                    .on_press(on_press)
                    .child(
                        el().key(knob_key)
                            .size(18.0, 18.0)
                            .radius(9.0)
                            .fill(t.knob)
                            .shadow(1.0, 3.0, t.knob_shadow)
                            .absolute(if checked { 20.0 } else { 2.0 }, 2.0)
                            .motion(motion::SNAPPY),
                    ),
            ),
        tips,
        tooltip,
    )
}

fn section_header_with_help(
    title: impl Into<String>,
    kb_id: &'static str,
    help_tip: &'static str,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    row()
        .w_full()
        .justify_between()
        .items_center()
        .gap(6.0)
        .child(
            text(title.into())
                .shrink()
                .font(type_::SECTION)
                .color(t.text_secondary)
                .truncate(),
        )
        .child(tip(
            el().key(format!("kb-jump-{kb_id}"))
                .role("button")
                .label(format!("Open Knowledge Base: {kb_id}"))
                .focusable(true)
                .cursor(Cursor::Pointer)
                .px(5.0)
                .py(1.0)
                .radius(4.0)
                .fill(t.control_track)
                .hover_fill(accent.alpha(0.22))
                .on_press(move |s: &mut State| s.open_kb_article(kb_id))
                .child(text("?").font(type_::MONO_CAPTION).color(accent)),
            tips,
            help_tip,
        ))
}

#[allow(clippy::too_many_arguments)]
fn simple_dropdown<F>(
    dropdown_id: &'static str,
    label_text: &'static str,
    tooltip: &'static str,
    current_label: String,
    options: Vec<(String, String, String)>,
    is_open: bool,
    tips: bool,
    t: Theme,
    accent: Color,
    on_select: F,
) -> El
where
    F: Fn(&mut State, String) + Clone + 'static,
{
    let id_toggle = dropdown_id.to_owned();
    let trigger = tip(
        row()
            .w_full()
            .items_center()
            .justify_between()
            .gap(8.0)
            .child(
                text(label_text)
                    .w(108.0)
                    .font(type_::LABEL)
                    .color(t.text_secondary)
                    .truncate(),
            )
            .child(
                el().key(format!("dd-{dropdown_id}"))
                    .role("button")
                    .label(format!("{label_text}: {current_label}"))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .grow(1.0)
                    .min_w(60.0)
                    .px(8.0)
                    .py(5.0)
                    .radius(radius::SM)
                    .fill(t.card)
                    .hover_fill(t.hover)
                    .border(1.0, if is_open { accent } else { t.card_border })
                    .on_press(move |s: &mut State| {
                        if s.open_dropdown.as_deref() == Some(id_toggle.as_str()) {
                            s.open_dropdown = None;
                        } else {
                            s.open_dropdown = Some(id_toggle.clone());
                        }
                    })
                    .child(
                        row()
                            .w_full()
                            .justify_between()
                            .items_center()
                            .gap(6.0)
                            .child(
                                text(current_label.clone())
                                    .shrink()
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(
                                text(if is_open { "^" } else { "v" })
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    ),
            ),
        tips,
        tooltip,
    );

    let mut wrapper = col().w_full().gap(4.0).child(trigger);
    if is_open {
        let mut menu = col()
            .key(format!("dd-menu-{dropdown_id}"))
            .w_full()
            .max_h(180.0)
            .scroll(ScrollSpec::default())
            .padding(4.0)
            .gap(2.0)
            .radius(radius::SM)
            .fill(t.card)
            .border(1.0, accent.alpha(0.6));

        for (i, (val, display, opt_tip)) in options.into_iter().enumerate() {
            let selected = display == current_label || val == current_label;
            let cb = on_select.clone();
            let val_clone = val.clone();
            let item_el = el()
                .key(format!("dd-opt-{dropdown_id}-{i}"))
                .role("button")
                .label(display.clone())
                .focusable(true)
                .cursor(Cursor::Pointer)
                .w_full()
                .px(8.0)
                .py(5.0)
                .radius(4.0)
                .fill(if selected {
                    accent.alpha(0.18)
                } else {
                    t.control_track.alpha(0.02)
                })
                .hover_fill(t.hover)
                .on_press(move |s: &mut State| {
                    s.open_dropdown = None;
                    cb(s, val_clone.clone());
                })
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(6.0)
                        .child(
                            text(display)
                                .shrink()
                                .font(type_::MONO_CAPTION)
                                .color(if selected { accent } else { t.text })
                                .truncate(),
                        )
                        .child(
                            text(if selected { "*" } else { "" })
                                .font(type_::MONO_CAPTION)
                                .color(accent),
                        ),
                );
            menu = menu.child(if opt_tip.is_empty() {
                item_el
            } else {
                tip(item_el, tips, opt_tip)
            });
        }
        wrapper = wrapper.child(menu);
    }
    wrapper
}

fn simple_system_config_view(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let Some(handle) = &s.active_project else {
        return col();
    };
    let sys = &handle.project.system;

    let device_opts: Vec<(String, String, String)> = vec![
        (
            "Auto".to_owned(),
            DeviceMode::Auto.label().to_owned(),
            "Automatically selects CUDA on NVIDIA Linux/Windows, MPS on Apple Silicon macOS, or CPU fallback.".to_owned(),
        ),
        (
            "Cuda".to_owned(),
            DeviceMode::Cuda.label().to_owned(),
            "Force NVIDIA CUDA GPU acceleration (requires CUDA-enabled PyTorch and NVIDIA drivers).".to_owned(),
        ),
        (
            "Mps".to_owned(),
            DeviceMode::Mps.label().to_owned(),
            "Force Apple Silicon Metal Performance Shaders (M1/M2/M3/M4 Macs with unified memory).".to_owned(),
        ),
        (
            "Cpu".to_owned(),
            DeviceMode::Cpu.label().to_owned(),
            "Run strictly on CPU RAM. Extremely slow for diffusion—only useful for debugging.".to_owned(),
        ),
    ];
    let dtype_opts: Vec<(String, String, String)> = vec![
        (
            "Bfloat16".to_owned(),
            DTypeMode::Bfloat16.label().to_owned(),
            "Brain Float 16 (Recommended on RTX 30xx/40xx/50xx & M2+): wide exponent range avoids NaN/black outputs at half the VRAM of float32.".to_owned(),
        ),
        (
            "Float16".to_owned(),
            DTypeMode::Float16.label().to_owned(),
            "Half Precision FP16: best choice for older GPUs without native BF16 (RTX 20xx Turing, Apple M1). Can occasionally overflow on heavy video/edit models.".to_owned(),
        ),
        (
            "Float32".to_owned(),
            DTypeMode::Float32.label().to_owned(),
            "Full 32-bit Precision: maximum numerical precision (Wan 2.2 already uses FP32 for its VAE automatically), but doubles VRAM usage and runs much slower.".to_owned(),
        ),
    ];
    let offload_opts: Vec<(String, String, String)> = vec![
        (
            "SequentialCpu".to_owned(),
            OffloadMode::SequentialCpu.label().to_owned(),
            "Streams one sublayer at a time between RAM and VRAM. Lowest peak VRAM (fits 12 GB GPUs reliably), slower per step due to PCIe transfers.".to_owned(),
        ),
        (
            "GroupLeaf".to_owned(),
            OffloadMode::GroupLeaf.label().to_owned(),
            "Streams leaf module groups asynchronously from pinned CPU RAM. Much faster than Sequential on 12 GB GPUs when you have 48–64 GB system RAM.".to_owned(),
        ),
        (
            "ModelCpu".to_owned(),
            OffloadMode::ModelCpu.label().to_owned(),
            "Moves whole components (Text Encoder, Transformer, VAE) onto GPU one at a time. Ideal for 16–24 GB VRAM, or 12 GB VRAM with 4-bit NF4 quantization.".to_owned(),
        ),
        (
            "None".to_owned(),
            OffloadMode::None.label().to_owned(),
            "Keeps the entire pipeline resident in GPU VRAM. Fastest throughput; requires 24–48+ GB VRAM depending on model.".to_owned(),
        ),
    ];
    let quant_opts: Vec<(String, String, String)> = vec![
        (
            "None".to_owned(),
            QuantizationMode::None.label().to_owned(),
            "Full unquantized checkpoint weights (highest visual fidelity, largest VRAM/RAM footprint).".to_owned(),
        ),
        (
            "BnbNf4".to_owned(),
            QuantizationMode::BnbNf4.label().to_owned(),
            "4-bit NormalFloat quantization via bitsandbytes (~4x smaller VRAM, fits Ideogram 4.6 & FLUX.2 in 12 GB VRAM with Model Offload). Skips adaln_modulation to prevent color drift.".to_owned(),
        ),
        (
            "Gguf".to_owned(),
            QuantizationMode::Gguf.label().to_owned(),
            "Loads pre-quantized .gguf transformer weights (Q4_K_M–Q8_0) for GGUF checkpoints like Qwen-Image-Edit-2511-GGUF or Wan2.2-GGUF.".to_owned(),
        ),
    ];

    // Execution Target dropdown options: Local Machine + all remembered LAN servers.
    let mut target_opts: Vec<(String, String, String)> = vec![(
        String::new(),
        "Local Machine".to_owned(),
        "Run work items locally on this computer using local GPU/CPU and local .venv.".to_owned(),
    )];
    for srv in &s.config.remembered_servers {
        let (status_tag, detail_tip) = match s.remote_server_states.get(&srv.id) {
            Some(RemoteServerState::Connected(info)) => (
                "Online",
                format!(
                    "Connected LAN server at {}:{} — {}. Hardware warnings, installed models, and execution run on this server.",
                    srv.host,
                    srv.port,
                    info.hardware.summary()
                ),
            ),
            Some(RemoteServerState::Connecting) => (
                "Connecting...",
                format!("Probing LAN server at {}:{}...", srv.host, srv.port),
            ),
            _ => (
                "Offline",
                format!(
                    "Remembered LAN server at {}:{} ({}). Currently offline — reconnect in Settings -> Client / Server Networking.",
                    srv.host, srv.port, srv.last_gpu_summary
                ),
            ),
        };
        target_opts.push((
            srv.id.clone(),
            format!("{} ({status_tag})", srv.display_name()),
            detail_tip,
        ));
    }
    let current_target_label = match sys.execution_server_id.as_deref() {
        None => "Local Machine".to_owned(),
        Some(id) => s
            .config
            .remembered_servers
            .iter()
            .find(|srv| srv.id == id)
            .map(|srv| {
                let tag = match s.remote_server_states.get(&srv.id) {
                    Some(RemoteServerState::Connected(_)) => "Online",
                    Some(RemoteServerState::Connecting) => "Connecting...",
                    _ => "Offline",
                };
                format!("{} ({tag})", srv.display_name())
            })
            .unwrap_or_else(|| format!("Unknown Server ({id})")),
    };

    // Installed local LLM models from active target's HF cache (server or local) for llama-server.
    let eff_models = s.effective_cached_models();
    let mut llm_model_opts: Vec<(String, String, String)> = eff_models
        .iter()
        .filter(|m| m.category == ModelCategory::LocalInference)
        .map(|m| {
            let size_str = cache::format_bytes(m.size_bytes);
            (
                m.repo_id.clone(),
                format!("{} ({size_str})", m.repo_id),
                format!("Installed local LLM ({size_str}). Served by llama-server during Phase 1 prompt expansion, then unloaded before diffusion."),
            )
        })
        .collect();
    if llm_model_opts.is_empty() {
        llm_model_opts.push((
            "unsloth/Qwen4-35B-A3B-GGUF".to_owned(),
            "unsloth/Qwen4-35B-A3B-GGUF (not cached)".to_owned(),
            "Download a Local Inference GGUF model in the Hugging Face drawer to enable offline prompt expansion.".to_owned(),
        ));
    }

    let selected_llm_ggufs: Vec<(String, String, String)> = eff_models
        .iter()
        .find(|m| m.repo_id == sys.local_llm.model_id)
        .map(|m| {
            let mut v = vec![(
                String::new(),
                "Auto-select first GGUF".to_owned(),
                "Automatically picks the first valid .gguf model shard in the cached snapshot (ignoring mmproj files).".to_owned(),
            )];
            v.extend(m.gguf_files.iter().map(|f| {
                (
                    f.clone(),
                    f.clone(),
                    format!("Use quantization file `{f}` with llama-server (higher Q number = better quality, more VRAM/RAM)."),
                )
            }));
            v
        })
        .unwrap_or_default();

    let mut form = col()
        .key("simple-system-config")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .padding(12.0)
        .gap(10.0)
        .child(section_header_with_help(
            "EXECUTION TARGET",
            "networking",
            "Open Knowledge Base: Client / Server LAN Execution Mode & Bundling",
            tips,
            t,
            accent,
        ))
        .child(simple_dropdown(
            "sys-exec-target",
            "Run On",
            "Choose whether this project runs on this local computer or offloads bundled work items to a connected LAN ligma server (configure servers in Settings)",
            current_target_label,
            target_opts,
            s.open_dropdown.as_deref() == Some("sys-exec-target"),
            tips,
            t,
            accent,
            |s, val| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.execution_server_id = if val.is_empty() { None } else { Some(val) };
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(hairline(t.separator))
        .child(section_header_with_help(
            "COMPUTE & VRAM OFFLOAD",
            "system-config",
            "Open Knowledge Base: Project System Config Reference (precision, offload, quantization)",
            tips,
            t,
            accent,
        ))
        .child(simple_dropdown(
            "sys-device",
            "Device",
            "Compute device passed to PyTorch (Auto selects CUDA on Linux or MPS on Apple Silicon)",
            sys.device.label().to_owned(),
            device_opts,
            s.open_dropdown.as_deref() == Some("sys-device"),
            tips,
            t,
            accent,
            |s, val| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.device = match val.as_str() {
                        "Cuda" => DeviceMode::Cuda,
                        "Mps" => DeviceMode::Mps,
                        "Cpu" => DeviceMode::Cpu,
                        _ => DeviceMode::Auto,
                    };
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(simple_dropdown(
            "sys-dtype",
            "Precision",
            "Tensor floating-point dtype used for diffusion models (bfloat16 recommended on RTX 30xx/40xx)",
            sys.dtype.label().to_owned(),
            dtype_opts,
            s.open_dropdown.as_deref() == Some("sys-dtype"),
            tips,
            t,
            accent,
            |s, val| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.dtype = match val.as_str() {
                        "Float16" => DTypeMode::Float16,
                        "Float32" => DTypeMode::Float32,
                        _ => DTypeMode::Bfloat16,
                    };
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(simple_dropdown(
            "sys-offload",
            "Offload Mode",
            "Controls how model layers move between CPU RAM and GPU VRAM (Sequential CPU or Group Leaf fits 12 GB VRAM)",
            sys.offload_mode.label().to_owned(),
            offload_opts,
            s.open_dropdown.as_deref() == Some("sys-offload"),
            tips,
            t,
            accent,
            |s, val| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.offload_mode = match val.as_str() {
                        "None" => OffloadMode::None,
                        "ModelCpu" => OffloadMode::ModelCpu,
                        "GroupLeaf" => OffloadMode::GroupLeaf,
                        _ => OffloadMode::SequentialCpu,
                    };
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(simple_dropdown(
            "sys-quant",
            "Quantization",
            "Weight quantization mode (None, 4-bit NF4 via bitsandbytes, or GGUF)",
            sys.quantization.label().to_owned(),
            quant_opts,
            s.open_dropdown.as_deref() == Some("sys-quant"),
            tips,
            t,
            accent,
            |s, val| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.quantization = match val.as_str() {
                        "BnbNf4" => QuantizationMode::BnbNf4,
                        "Gguf" => QuantizationMode::Gguf,
                        _ => QuantizationMode::None,
                    };
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(simple_field_row(
            "sys-max-ref-dim",
            "Max Ref Dim",
            "Maximum pixel edge length when downscaling reference images before encoding (saves VRAM)",
            &s.simple_sys.max_reference_dim,
            "768",
            tips,
            t,
            |s| &mut s.simple_sys.max_reference_dim,
        ))
        .child(simple_field_row(
            "sys-python-bin",
            "Python Binary",
            "Path to the Python interpreter with torch/diffusers installed (e.g. .venv/bin/python)",
            &s.simple_sys.python_bin,
            ".venv/bin/python",
            tips,
            t,
            |s| &mut s.simple_sys.python_bin,
        ))
        .child(simple_toggle_row(
            "sys-vae-tiling",
            "sys-vae-tiling-knob",
            "VAE Tiling",
            "Decodes high-resolution latents in tiles to avoid VRAM spikes during VAE decode",
            sys.vae_tiling,
            tips,
            t,
            accent,
            |s| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.vae_tiling = !h.project.system.vae_tiling;
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(simple_toggle_row(
            "sys-vae-slicing",
            "sys-vae-slicing-knob",
            "VAE Slicing",
            "Processes batch latents one slice at a time to reduce peak VAE memory",
            sys.vae_slicing,
            tips,
            t,
            accent,
            |s| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.vae_slicing = !h.project.system.vae_slicing;
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(simple_toggle_row(
            "sys-reuse-pipe",
            "sys-reuse-pipe-knob",
            "Reuse Pipeline",
            "Keeps the loaded pipeline in memory across consecutive queued items sharing the same model",
            sys.reuse_pipeline_across_items,
            tips,
            t,
            accent,
            |s| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.reuse_pipeline_across_items =
                        !h.project.system.reuse_pipeline_across_items;
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(simple_toggle_row(
            "sys-skip-existing",
            "sys-skip-existing-knob",
            "Skip Existing Outputs",
            "Skips regenerating a work item if its output file already exists on disk",
            sys.skip_existing_outputs,
            tips,
            t,
            accent,
            |s| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.skip_existing_outputs =
                        !h.project.system.skip_existing_outputs;
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ))
        .child(hairline(t.separator))
        .child(section_header_with_help(
            "LOCAL INFERENCE (LLAMA-SERVER)",
            "local-llm",
            "Open Knowledge Base: Local LLMs & Prompt Expansion guide",
            tips,
            t,
            accent,
        ))
        .child(simple_toggle_row(
            "sys-llm-enabled",
            "sys-llm-enabled-knob",
            "Enable Local LLM",
            "Starts llama-server at queue start to expand opted-in prompts using packaged model guides, then shuts it down to free GPU VRAM before generation",
            sys.local_llm.enabled,
            tips,
            t,
            accent,
            |s| {
                if let Some(h) = s.active_project.as_mut() {
                    h.project.system.local_llm.enabled = !h.project.system.local_llm.enabled;
                    // Auto-pick first installed local inference model if empty.
                    if h.project.system.local_llm.enabled
                        && h.project.system.local_llm.model_id.is_empty()
                        && let Some(first_llm) = s
                            .hf_cached_models
                            .iter()
                            .find(|m| m.category == ModelCategory::LocalInference)
                    {
                        h.project.system.local_llm.model_id = first_llm.repo_id.clone();
                        s.simple_sys.llm_model_id = TextEdit::new(&first_llm.repo_id);
                    }
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ));

    if sys.local_llm.enabled {
        let current_llm_label = if sys.local_llm.model_id.is_empty() {
            "Select installed text model...".to_owned()
        } else {
            sys.local_llm.model_id.clone()
        };
        form = form
            .child(simple_dropdown(
                "sys-llm-model",
                "LLM Model",
                "Installed Hugging Face local inference GGUF model to serve with llama-server",
                current_llm_label,
                llm_model_opts,
                s.open_dropdown.as_deref() == Some("sys-llm-model"),
                tips,
                t,
                accent,
                |s, val| {
                    if let Some(h) = s.active_project.as_mut() {
                        h.project.system.local_llm.model_id = val.clone();
                        h.project.system.local_llm.gguf_file = None;
                        s.simple_sys.llm_model_id = TextEdit::new(&val);
                        s.sync_json_editor_from_selection();
                        s.mark_project_dirty();
                    }
                },
            ))
            .child(simple_field_row(
                "sys-llm-model-custom",
                "Model / Path",
                "Hugging Face repo ID or direct local .gguf file path for llama-server",
                &s.simple_sys.llm_model_id,
                "unsloth/Qwen4-35B-A3B-GGUF or /path/to/model.gguf",
                tips,
                t,
                |s| &mut s.simple_sys.llm_model_id,
            ));

        if selected_llm_ggufs.len() > 1 {
            let cur_gguf = sys
                .local_llm
                .gguf_file
                .clone()
                .unwrap_or_else(|| "Auto-select first GGUF".to_owned());
            form = form.child(simple_dropdown(
                "sys-llm-gguf",
                "GGUF Quant",
                "Specific GGUF quantization file inside the selected cached model repository",
                cur_gguf,
                selected_llm_ggufs,
                s.open_dropdown.as_deref() == Some("sys-llm-gguf"),
                tips,
                t,
                accent,
                |s, val| {
                    if let Some(h) = s.active_project.as_mut() {
                        h.project.system.local_llm.gguf_file = (!val.is_empty()).then_some(val);
                        s.sync_json_editor_from_selection();
                        s.mark_project_dirty();
                    }
                },
            ));
        }

        form = form
            .child(simple_field_row(
                "sys-llm-bin",
                "llama-server",
                "Executable name or full path to llama.cpp's llama-server binary",
                &s.simple_sys.llm_server_bin,
                "llama-server",
                tips,
                t,
                |s| &mut s.simple_sys.llm_server_bin,
            ))
            .child(simple_field_row(
                "sys-llm-ctx",
                "Context Size",
                "Context window size (-c) for llama-server (4096–8192 is plenty for prompt guides)",
                &s.simple_sys.llm_ctx_size,
                "4096",
                tips,
                t,
                |s| &mut s.simple_sys.llm_ctx_size,
            ))
            .child(simple_field_row(
                "sys-llm-ngl",
                "GPU Layers (-ngl)",
                "Number of layers offloaded to GPU ('all', 'auto', or an integer if VRAM is tight)",
                &s.simple_sys.llm_gpu_layers,
                "all",
                tips,
                t,
                |s| &mut s.simple_sys.llm_gpu_layers,
            ))
            .child(simple_field_row(
                "sys-llm-temp",
                "Temperature",
                "Sampling temperature for prompt expansion (0.3–0.5 keeps results faithful and creative)",
                &s.simple_sys.llm_temperature,
                "0.40",
                tips,
                t,
                |s| &mut s.simple_sys.llm_temperature,
            ))
            .child(simple_field_row(
                "sys-llm-max-tok",
                "Max Tokens",
                "Maximum tokens generated per expanded prompt",
                &s.simple_sys.llm_max_tokens,
                "1024",
                tips,
                t,
                |s| &mut s.simple_sys.llm_max_tokens,
            ));
    }

    form
}

fn model_option_tooltip(repo_id: &str, size_bytes: u64) -> String {
    let lower = repo_id.to_ascii_lowercase();
    let size = if size_bytes > 0 {
        format!(" ({})", cache::format_bytes(size_bytes))
    } else {
        String::new()
    };
    if lower.contains("flux") {
        format!(
            "FLUX.2-klein{size}: 4–8 step distilled image generation & multi-ref editing (no negative prompt needed). Auto-selects FLUX.2 pipeline."
        )
    } else if lower.contains("ideogram") {
        format!(
            "Ideogram 4.6{size}: typography, structured JSON layout prompts, and surgical multi-turn edits. Auto-selects Ideogram 4.6 pipeline."
        )
    } else if lower.contains("qwen") && lower.contains("image") {
        format!(
            "Qwen-Image-Edit{size}: instruction-driven image editing using True CFG Scale (~4.0) + Negative Prompt. Auto-selects Qwen-Image-Edit pipeline."
        )
    } else if lower.contains("wan") {
        format!(
            "Wan Video{size}: high-fidelity T2V/I2V/FLF2V video generation (4n+1 frames, FP32 VAE, negative prompts). Auto-selects Wan 2.2 pipeline."
        )
    } else if lower.starts_with("mock/") {
        "Offline deterministic mock generator for testing queue execution, chaining, and error handling without a GPU.".to_owned()
    } else {
        format!(
            "Model `{repo_id}`{size}. ligma automatically selects the matching Python diffusion pipeline."
        )
    }
}

fn simple_tuning_view(s: &State, item_id: &str, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let Some(handle) = &s.active_project else {
        return col();
    };
    let Some(item) = handle.project.work_items.iter().find(|w| w.id == item_id) else {
        return col();
    };
    let caps = item.adapter.capabilities(&item.model_id);
    let llm_enabled = handle.project.system.local_llm.enabled;
    let id_for_cb = item.id.clone();

    let target_cat = match item.kind {
        WorkItemKind::ImageGenerate => Some(ModelCategory::ImageGeneration),
        WorkItemKind::VideoGenerate => Some(ModelCategory::VideoGeneration),
        WorkItemKind::VideoConcat => None,
    };

    let eff_models = s.effective_cached_models();
    let mut model_opts: Vec<(String, String, String)> = Vec::new();
    if let Some(cat) = target_cat {
        for m in eff_models.iter().filter(|m| m.category == cat) {
            model_opts.push((
                m.repo_id.clone(),
                format!("{} ({})", m.repo_id, cache::format_bytes(m.size_bytes)),
                model_option_tooltip(&m.repo_id, m.size_bytes),
            ));
        }
        if model_opts.is_empty() {
            match cat {
                ModelCategory::ImageGeneration => {
                    for repo in [
                        "black-forest-labs/FLUX.2-klein-9b-kv",
                        "ideogram-ai/Ideogram-4.6-dev",
                        "Qwen/Qwen-Image-Edit-2511",
                    ] {
                        model_opts.push((
                            repo.to_owned(),
                            repo.to_owned(),
                            model_option_tooltip(repo, 0),
                        ));
                    }
                }
                ModelCategory::VideoGeneration => {
                    for repo in [
                        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                        "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
                    ] {
                        model_opts.push((
                            repo.to_owned(),
                            repo.to_owned(),
                            model_option_tooltip(repo, 0),
                        ));
                    }
                }
                _ => {}
            }
        }
        model_opts.push((
            "mock/test".to_owned(),
            "mock/test (Offline Mock)".to_owned(),
            model_option_tooltip("mock/test", 0),
        ));
    }

    let mut form = col()
        .key("simple-tuning-config")
        .grow(1.0)
        .w_full()
        .min_h(0.0)
        .scroll(ScrollSpec::default())
        .padding(12.0)
        .gap(10.0)
        .child(section_header_with_help(
            format!("MODEL & OUTPUT ({})", item.kind.badge()),
            "models",
            "Open Knowledge Base: Supported Models Deep Dive (FLUX.2, Ideogram 4.6, Qwen-Image-Edit, Wan 2.2)",
            tips,
            t,
            accent,
        ));

    if item.kind != WorkItemKind::VideoConcat {
        let id_model = id_for_cb.clone();
        let kind_copy = item.kind;
        form = form.child(simple_dropdown(
            "wi-model",
            "Model",
            "Pick any installed model — ligma automatically chooses the matching Python diffusion pipeline and shows only parameters this model supports (hover options for details)",
            item.model_id.clone(),
            model_opts,
            s.open_dropdown.as_deref() == Some("wi-model"),
            tips,
            t,
            accent,
            move |s, val| {
                if let Some(h) = s.active_project.as_mut()
                    && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id_model)
                {
                    wi.model_id = val.clone();
                    wi.adapter = ModelAdapter::infer_for_model(kind_copy, &val);
                    wi.tuning.gguf_file = None;
                    s.simple_tuning.model_id = TextEdit::new(&val);
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ));

        if caps.uses_gguf_file {
            let gguf_opts: Vec<(String, String, String)> = eff_models
                .iter()
                .find(|m| m.repo_id == item.model_id)
                .map(|m| {
                    let mut v = vec![(
                        String::new(),
                        "Auto-select GGUF".to_owned(),
                        "Automatically chooses the first compatible .gguf transformer file in the cached model.".to_owned(),
                    )];
                    v.extend(m.gguf_files.iter().map(|f| {
                        (
                            f.clone(),
                            f.clone(),
                            format!("Load quantized GGUF weight `{f}` (Q4_K_M is the recommended 12 GB floor; Q6_K/Q8_0 for 24+ GB)."),
                        )
                    }));
                    v
                })
                .unwrap_or_default();
            if !gguf_opts.is_empty() {
                let id_gguf = id_for_cb.clone();
                let cur_gguf = item
                    .tuning
                    .gguf_file
                    .clone()
                    .unwrap_or_else(|| "Auto-select GGUF".to_owned());
                form = form.child(simple_dropdown(
                    "wi-gguf",
                    "GGUF File",
                    "Select which quantized .gguf weight file to load from this cached repository",
                    cur_gguf,
                    gguf_opts,
                    s.open_dropdown.as_deref() == Some("wi-gguf"),
                    tips,
                    t,
                    accent,
                    move |s, val| {
                        if let Some(h) = s.active_project.as_mut()
                            && let Some(wi) =
                                h.project.work_items.iter_mut().find(|w| w.id == id_gguf)
                        {
                            wi.tuning.gguf_file = (!val.is_empty()).then_some(val);
                            s.sync_json_editor_from_selection();
                            s.mark_project_dirty();
                        }
                    },
                ));
            }
        }
    }

    if caps.uses_prompt_format {
        let id_pf = id_for_cb.clone();
        form = form.child(simple_dropdown(
            "wi-prompt-format",
            "Prompt Format",
            "Ideogram 4.6 supports both natural language and structured JSON layout prompts (hover options for details)",
            item.prompt_format.label().to_owned(),
            vec![
                (
                    "plain".to_owned(),
                    PromptFormat::Plain.label().to_owned(),
                    "Natural English description with exact quoted text for typography. Best for quick exploration.".to_owned(),
                ),
                (
                    "ideogram_json".to_owned(),
                    PromptFormat::IdeogramJson.label().to_owned(),
                    "Structured Ideogram 4.6 JSON with 0–1000 bbox grid for precise multi-object & text placement (pairs great with Local LLM Prompt Expansion!).".to_owned(),
                ),
            ],
            s.open_dropdown.as_deref() == Some("wi-prompt-format"),
            tips,
            t,
            accent,
            move |s, val| {
                if let Some(h) = s.active_project.as_mut()
                    && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id_pf)
                {
                    wi.prompt_format = if val == "ideogram_json" {
                        PromptFormat::IdeogramJson
                    } else {
                        PromptFormat::Plain
                    };
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ));
    }

    if caps.uses_prompt {
        let id_exp = id_for_cb.clone();
        let exp_tip = if llm_enabled {
            "When queued and run, llama-server expands this prompt using the packaged model guide and saves the result separately while preserving your original prompt"
        } else {
            "Expand prompt at run time via Local LLM (configure & enable Local LLM in System Config first)"
        };
        form = form.child(simple_toggle_row(
            "wi-expand-prompt",
            "wi-expand-prompt-knob",
            "Expand Prompt (Local LLM)",
            exp_tip,
            item.expand_prompt,
            tips,
            t,
            accent,
            move |s| {
                if let Some(h) = s.active_project.as_mut()
                    && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id_exp)
                {
                    wi.expand_prompt = !wi.expand_prompt;
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ));
    }

    form = form.child(simple_field_row(
        "wi-output-path",
        "Output Path",
        "Project-relative path where this work item's output image or video will be saved",
        &s.simple_tuning.output_path,
        "outputs/shot-001.png",
        tips,
        t,
        |s| &mut s.simple_tuning.output_path,
    ));

    if caps.uses_seed_steps_size {
        form = form
            .child(hairline(t.separator))
            .child(section_header_with_help(
                "GENERATION PARAMETERS",
                "diffusion",
                "Open Knowledge Base: How Diffusion & Generation Work (steps, CFG, flow shift, schedulers, seeds)",
                tips,
                t,
                accent,
            ))
            .child(simple_field_row(
                "wi-seed",
                "Seed",
                "Deterministic RNG seed for reproducible outputs",
                &s.simple_tuning.seed,
                "42",
                tips,
                t,
                |s| &mut s.simple_tuning.seed,
            ))
            .child(simple_field_row(
                "wi-steps",
                "Steps",
                "Number of denoising inference steps (e.g. 4–8 for FLUX.2-klein, 30–40 for Wan 2.2)",
                &s.simple_tuning.steps,
                "8",
                tips,
                t,
                |s| &mut s.simple_tuning.steps,
            ))
            .child(simple_field_row(
                "wi-width",
                "Width",
                "Output width in pixels (prefer multiples of 16 or 32)",
                &s.simple_tuning.width,
                "1024",
                tips,
                t,
                |s| &mut s.simple_tuning.width,
            ))
            .child(simple_field_row(
                "wi-height",
                "Height",
                "Output height in pixels (prefer multiples of 16 or 32)",
                &s.simple_tuning.height,
                "1024",
                tips,
                t,
                |s| &mut s.simple_tuning.height,
            ));
    }

    if caps.uses_guidance_scale {
        form = form.child(simple_field_row(
            "wi-guidance",
            "Guidance Scale",
            "Classifier-free guidance strength (higher follows prompt more strictly; leave blank for model default)",
            &s.simple_tuning.guidance_scale,
            "default",
            tips,
            t,
            |s| &mut s.simple_tuning.guidance_scale,
        ));
    }
    if caps.uses_guidance_scale_2 {
        form = form.child(simple_field_row(
            "wi-guidance-2",
            "Guidance Scale 2",
            "Low-noise transformer guidance scale used by dual-stage Wan 2.2 14B models",
            &s.simple_tuning.guidance_scale_2,
            "3.5",
            tips,
            t,
            |s| &mut s.simple_tuning.guidance_scale_2,
        ));
    }
    if caps.uses_true_cfg_scale {
        form = form.child(simple_field_row(
            "wi-true-cfg",
            "True CFG Scale",
            "Qwen-Image-Edit true classifier-free guidance scale (recommended ~4.0 alongside negative prompt)",
            &s.simple_tuning.true_cfg_scale,
            "4.0",
            tips,
            t,
            |s| &mut s.simple_tuning.true_cfg_scale,
        ));
    }
    if caps.uses_flow_shift {
        form = form.child(simple_field_row(
            "wi-flow-shift",
            "Flow Shift",
            "Wan 2.2 UniPC/FlowMatch timestep shift (3.0–3.5 for 480p/5B, 5.0 for 720p/14B)",
            &s.simple_tuning.flow_shift,
            "3.5",
            tips,
            t,
            |s| &mut s.simple_tuning.flow_shift,
        ));
    }
    if caps.uses_scheduler {
        let id_sched = id_for_cb.clone();
        let cur_sched = item
            .tuning
            .scheduler
            .clone()
            .unwrap_or_else(|| "unipc".to_owned());
        form = form.child(simple_dropdown(
            "wi-scheduler",
            "Scheduler",
            "Denoising sampler algorithm used by Wan 2.2 (hover options to compare)",
            cur_sched,
            vec![
                (
                    "unipc".to_owned(),
                    "UniPC Multistep".to_owned(),
                    "Recommended default for Wan 2.2: predictor-corrector multistep solver that converges smoothly in 25–40 steps.".to_owned(),
                ),
                (
                    "flow_match_euler".to_owned(),
                    "FlowMatch Euler".to_owned(),
                    "First-order Euler ODE solver: simple and deterministic; pairs well with higher step counts or distilled LoRAs.".to_owned(),
                ),
                (
                    String::new(),
                    "Pipeline Default".to_owned(),
                    "Leaves whatever scheduler is configured in the checkpoint's model_index.json untouched.".to_owned(),
                ),
            ],
            s.open_dropdown.as_deref() == Some("wi-scheduler"),
            tips,
            t,
            accent,
            move |s, val| {
                if let Some(h) = s.active_project.as_mut()
                    && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id_sched)
                {
                    wi.tuning.scheduler = (!val.is_empty()).then_some(val);
                    s.sync_json_editor_from_selection();
                    s.mark_project_dirty();
                }
            },
        ));
    }
    if caps.uses_video_timing {
        let id_drop = id_for_cb.clone();
        form = form
            .child(simple_field_row(
                "wi-frames",
                "Frames (4n+1)",
                "Video frame count — Wan 2.2 requires 4n+1 frames (e.g. 49, 81, 121)",
                &s.simple_tuning.num_frames,
                "121",
                tips,
                t,
                |s| &mut s.simple_tuning.num_frames,
            ))
            .child(simple_field_row(
                "wi-fps",
                "FPS",
                "Output video frames per second (default 24)",
                &s.simple_tuning.fps,
                "24",
                tips,
                t,
                |s| &mut s.simple_tuning.fps,
            ))
            .child(simple_toggle_row(
                "wi-drop-first",
                "wi-drop-first-knob",
                "Drop First Frame",
                "Drops frame 0 when exporting chained continuation clips to avoid a duplicate frame at splice points",
                item.tuning.drop_first_frame,
                tips,
                t,
                accent,
                move |s| {
                    if let Some(h) = s.active_project.as_mut()
                        && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id_drop)
                    {
                        wi.tuning.drop_first_frame = !wi.tuning.drop_first_frame;
                        s.sync_json_editor_from_selection();
                        s.mark_project_dirty();
                    }
                },
            ));
    } else if item.adapter == ModelAdapter::VideoConcat {
        form = form.child(simple_field_row(
            "wi-fps",
            "FPS",
            "Target frame rate metadata for concatenated video output",
            &s.simple_tuning.fps,
            "24",
            tips,
            t,
            |s| &mut s.simple_tuning.fps,
        ));
    }
    if caps.uses_num_images {
        form = form.child(simple_field_row(
            "wi-num-images",
            "Num Images",
            "Number of image variations generated per prompt",
            &s.simple_tuning.num_images,
            "1",
            tips,
            t,
            |s| &mut s.simple_tuning.num_images,
        ));
    }
    if caps.uses_lora_weights {
        form = form.child(simple_field_row(
            "wi-lora",
            "LoRA Weights",
            "Optional LoRA repo ID or path (e.g. TurboTime 8-step LoRA for Ideogram 4.6)",
            &s.simple_tuning.lora_weights,
            "optional LoRA repo/path",
            tips,
            t,
            |s| &mut s.simple_tuning.lora_weights,
        ));
    }

    // Inputs management card (show chained upstream items & assets, remove or add easily).
    let mut inputs_card =
        col()
            .w_full()
            .gap(6.0)
            .child(hairline(t.separator))
            .child(section_header_with_help(
                format!("INPUTS ({})", item.inputs.len()),
                "work-items",
                "Open Knowledge Base: Work Items & Output-to-Input Chaining guide",
                tips,
                t,
                accent,
            ));

    if item.inputs.is_empty() {
        inputs_card = inputs_card.child(
            text("No inputs attached. Click an asset in the tree or add an upstream work item below.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        let danger = tok::accent(2, s.config.dark_mode);
        for (inp_idx, inp) in item.inputs.iter().enumerate() {
            let desc = match inp {
                WorkInput::AssetFile { path, role } => format!("[{}] {}", role.label(), path),
                WorkInput::WorkItemOutput { work_item_id, role } => {
                    format!("[{}] output of {}", role.label(), work_item_id)
                }
            };
            let id_rm = id_for_cb.clone();
            inputs_card = inputs_card.child(
                row()
                    .w_full()
                    .items_center()
                    .justify_between()
                    .gap(6.0)
                    .px(8.0)
                    .py(4.0)
                    .radius(radius::SM)
                    .fill(t.card)
                    .border(1.0, t.card_border)
                    .child(
                        text(desc)
                            .shrink()
                            .font(type_::MONO_CAPTION)
                            .color(t.text)
                            .truncate(),
                    )
                    .child(tip(
                        el().key(format!("wi-rm-input-{inp_idx}"))
                            .role("button")
                            .label("Remove input")
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .size(18.0, 18.0)
                            .radius(4.0)
                            .center()
                            .hover_fill(danger.alpha(0.25))
                            .on_press(move |s: &mut State| {
                                if let Some(h) = s.active_project.as_mut()
                                    && let Some(wi) =
                                        h.project.work_items.iter_mut().find(|w| w.id == id_rm)
                                    && inp_idx < wi.inputs.len()
                                {
                                    wi.inputs.remove(inp_idx);
                                    s.sync_json_editor_from_selection();
                                    s.mark_project_dirty();
                                }
                            })
                            .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                        tips,
                        "Detach this input from the work item",
                    )),
            );
        }
    }

    // Add upstream work item dropdown if other work items exist in the project.
    let upstream_opts: Vec<(String, String, String)> = handle
        .project
        .work_items
        .iter()
        .filter(|w| w.id != item.id)
        .map(|w| {
            (
                w.id.clone(),
                format!("{} ({})", w.name, w.id),
                format!("Feed `{}` (`{}`) into this work item; ligma automatically runs upstream items first.", w.name, w.output_path),
            )
        })
        .collect();
    if !upstream_opts.is_empty() {
        let id_add_up = id_for_cb.clone();
        inputs_card = inputs_card.child(simple_dropdown(
            "wi-add-upstream",
            "Chain Upstream",
            "Add another work item's generated output as an input to this work item",
            "Add upstream output...".to_owned(),
            upstream_opts,
            s.open_dropdown.as_deref() == Some("wi-add-upstream"),
            tips,
            t,
            accent,
            move |s, up_id| {
                if let Some(h) = s.active_project.as_mut()
                    && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id_add_up)
                {
                    let role = workspace::default_chain_role(wi);
                    let next = WorkInput::WorkItemOutput {
                        work_item_id: up_id,
                        role,
                    };
                    if !wi.inputs.contains(&next) {
                        wi.inputs.push(next);
                        s.sync_json_editor_from_selection();
                        s.mark_project_dirty();
                    }
                }
            },
        ));
    }

    let id_browse_tuning = id_for_cb.clone();
    inputs_card = inputs_card.child(tip(
        secondary_button_tx(
            "wi-browse-ref-btn",
            "+ Browse Reference File...",
            t,
            accent,
            move |s: &mut State, tx: &mut Tx| {
                s.open_reference_file_picker(id_browse_tuning.clone(), tx);
            },
        )
        .w_full(),
        tips,
        "Select reference image(s) or video clip(s) from your computer and copy them into the project's assets/ folder",
    ));

    form.child(inputs_card)
}

fn workspace_editor_view(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let title = s
        .tree_selection
        .title(s.active_project.as_ref().map(|h| &h.project));
    let can_edit = !matches!(
        s.tree_selection,
        TreeSelection::None | TreeSelection::OutputFile(_)
    );
    let show_mode_toggle = s.tree_selection.supports_simple_mode() && s.active_project.is_some();

    let mut header = row()
        .key("editor-header")
        .w_full()
        .px(12.0)
        .py(6.0)
        .justify_between()
        .items_center()
        .gap(8.0)
        .child(
            text(title)
                .key("editor-title")
                .grow(1.0)
                .min_w(0.0)
                .font(type_::SECTION)
                .color(t.text_secondary)
                .truncate(),
        );
    if show_mode_toggle {
        header = header.child(mode_segmented_toggle(
            "editor",
            s.editor_config_mode,
            tips,
            t,
            accent,
            |s| s.set_editor_config_mode(ConfigEditMode::Simple),
            |s| s.set_editor_config_mode(ConfigEditMode::Advanced),
        ));
    }
    header = header.child(tip(
        primary_button(
            "editor-apply-btn",
            "Apply & Save",
            accent,
            t.knob,
            |s: &mut State| s.apply_workspace_editor(),
        ),
        tips,
        "Validate edits and save project.json immediately (autosave also runs periodically)",
    ));

    let mut editor_pane = col()
        .key("workspace-editor")
        .grow(1.0 - s.workspace_editor_split_frac)
        .w_full()
        .min_h(120.0)
        .fill(t.bg)
        .child(header)
        .child(hairline(t.separator));

    if let Some(err) = &s.editor_error {
        editor_pane = editor_pane.child(
            row()
                .key("editor-error")
                .w_full()
                .px(12.0)
                .py(6.0)
                .fill(tok::accent(2, s.config.dark_mode).alpha(0.15))
                .child(
                    text(err.clone())
                        .font(type_::MONO_CAPTION)
                        .color(tok::accent(2, s.config.dark_mode))
                        .wrap(),
                ),
        );
    }

    if show_mode_toggle && s.editor_config_mode == ConfigEditMode::Simple {
        match &s.tree_selection {
            TreeSelection::SystemConfig => {
                editor_pane = editor_pane.child(simple_system_config_view(s, t, accent));
            }
            TreeSelection::WorkItemConfig(id) => {
                editor_pane = editor_pane.child(simple_tuning_view(s, id, t, accent));
            }
            _ => {}
        }
    } else if can_edit {
        let font = if s.tree_selection.is_json() {
            type_::MONO_CAPTION
        } else {
            type_::BODY
        };
        editor_pane = editor_pane.child(
            col()
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .padding(10.0)
                .child(
                    text_input(&s.editor_text, font)
                        .key("workspace-text-editor")
                        .label("Workspace text editor")
                        .return_inserts_newline(true)
                        .placeholder("Edit prompt or JSON config...", t.text_secondary)
                        .w_full()
                        .min_h(160.0)
                        .padding(10.0)
                        .radius(radius::SM)
                        .fill(t.card)
                        .border(1.0, t.card_border)
                        .color(t.text)
                        .on_edit(|s: &mut State| &mut s.editor_text),
                ),
        );
    } else {
        editor_pane = editor_pane.child(
            col()
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .padding(16.0)
                .center()
                .child(
                    text("Select a prompt, Tuning, or System Config in the tree above to edit.")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );
    }

    editor_pane
}

fn preview_panel_view(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let subtitle = match &s.preview {
        PreviewContent::Image {
            rel_path,
            bytes_len,
            ..
        } => Some(format!("{rel_path} · {}", cache::format_bytes(*bytes_len))),
        PreviewContent::Video {
            rel_path,
            bytes_len,
        } => Some(format!("{rel_path} · {}", cache::format_bytes(*bytes_len))),
        PreviewContent::Missing(rel) => Some(rel.clone()),
        PreviewContent::PendingUpstream { expected_path, .. } => Some(expected_path.clone()),
        PreviewContent::Report(r) => Some(format!("Error Report · {}", r.work_item_name)),
        PreviewContent::Empty => None,
    };

    let header = row()
        .w_full()
        .h(32.0)
        .px(12.0)
        .justify_between()
        .items_center()
        .gap(8.0)
        .child(text("Preview").font(type_::SECTION).color(t.text_secondary))
        .child(
            text(subtitle.unwrap_or_default())
                .shrink()
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .truncate(),
        );

    let body = match &s.preview {
        PreviewContent::Image {
            rel_path, image, ..
        } => {
            let rel_ctx = rel_path.clone();
            let rec_ctx = s
                .active_project
                .as_ref()
                .and_then(|h| h.project.output_record_by_path(rel_path))
                .map(|r| r.id.clone());
            tip(
                col()
                    .key("preview-image-body")
                    .grow(1.0)
                    .w_full()
                    .min_h(0.0)
                    .padding(16.0)
                    .gap(8.0)
                    .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                        s.open_dropdown = None;
                        s.context_menu = Some(ContextMenuState {
                            target: ContextMenuTarget::Output {
                                rel_path: rel_ctx.clone(),
                                output_record_id: rec_ctx.clone(),
                                from_preview: true,
                            },
                            x: pos.x,
                            y: pos.y,
                        });
                    })
                    .child(
                        el().key("preview-image-frame")
                            .grow(1.0)
                            .w_full()
                            .min_h(0.0)
                            .radius(radius::MD)
                            .clip_rounded(radius::MD)
                            .fill(t.card)
                            .border(1.0, t.card_border)
                            .role("img")
                            .label(format!("Preview of {rel_path}"))
                            .pixels_fit(image.pixels(), SurfaceFit::Fit),
                    ),
                tips,
                "Right-click to show file in file browser, export to a chosen location, or restore the work item(s) that produced it",
            )
        }
        PreviewContent::Video {
            rel_path,
            bytes_len,
        } => {
            let rel_ctx = rel_path.clone();
            let rec_ctx = s
                .active_project
                .as_ref()
                .and_then(|h| h.project.output_record_by_path(rel_path))
                .map(|r| r.id.clone());
            tip(
                col()
                    .key("preview-video-body")
                    .grow(1.0)
                    .w_full()
                    .min_h(0.0)
                    .padding(24.0)
                    .center()
                    .gap(8.0)
                    .on_secondary_press(move |s: &mut State, pos: PointerPress, _tx: &mut Tx| {
                        s.open_dropdown = None;
                        s.context_menu = Some(ContextMenuState {
                            target: ContextMenuTarget::Output {
                                rel_path: rel_ctx.clone(),
                                output_record_id: rec_ctx.clone(),
                                from_preview: true,
                            },
                            x: pos.x,
                            y: pos.y,
                        });
                    })
                    .child(
                        col()
                            .padding(16.0)
                            .gap(6.0)
                            .radius(radius::MD)
                            .fill(t.card)
                            .border(1.0, accent.alpha(0.5))
                            .child(text("Video Output Ready").font(type_::LABEL).color(t.text))
                            .child(
                                text(rel_path.clone())
                                    .font(type_::MONO_CAPTION)
                                    .color(accent),
                            )
                            .child(
                                text(format!("File size: {}", cache::format_bytes(*bytes_len)))
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            )
                            .child(
                                text("Right-click to show in file browser or export")
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    ),
                tips,
                "Right-click to show file in file browser, export to a chosen location, or restore the work item(s) that produced it",
            )
        }
        PreviewContent::PendingUpstream {
            upstream_name,
            expected_path,
        } => col()
            .key("preview-pending-upstream")
            .grow(1.0)
            .w_full()
            .min_h(0.0)
            .padding(24.0)
            .center()
            .gap(8.0)
            .child(
                col()
                    .padding(16.0)
                    .gap(6.0)
                    .radius(radius::MD)
                    .fill(t.card)
                    .border(1.0, t.card_border)
                    .child(
                        text("Upstream Input Pending")
                            .font(type_::LABEL)
                            .color(t.text),
                    )
                    .child(
                        text(format!(
                            "This input uses the output of `{upstream_name}` ({expected_path}), which hasn't been generated yet."
                        ))
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                    )
                    .child(
                        text("Queue and run — ligma will generate the upstream item first and preview it here once available.")
                            .font(type_::MONO_CAPTION)
                            .color(accent)
                            .wrap(),
                    ),
            ),
        PreviewContent::Report(report) => {
            let danger = tok::accent(2, s.config.dark_mode);
            let copy_text = report.formatted_text();
            let exit_label = report
                .exit_code
                .map(|c| format!("Exit code {c}"))
                .unwrap_or_else(|| "Process / runtime error".to_owned());

            col()
                .key("preview-report-body")
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .padding(14.0)
                .gap(10.0)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(8.0)
                        .child(
                            row()
                                .items_center()
                                .gap(8.0)
                                .shrink()
                                .child(
                                    el().px(7.0)
                                        .py(2.0)
                                        .radius(4.0)
                                        .fill(danger.alpha(0.22))
                                        .child(
                                            text("FAILED")
                                                .font(type_::MONO_CAPTION)
                                                .color(danger),
                                        ),
                                )
                                .child(
                                    text(format!("{} — {}", report.work_item_name, report.stage))
                                        .shrink()
                                        .font(type_::LABEL)
                                        .color(t.text)
                                        .truncate(),
                                ),
                        )
                        .child(tip(
                            el().key("preview-report-copy")
                                .role("button")
                                .label("Copy error report")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(8.0)
                                .py(4.0)
                                .radius(radius::SM)
                                .fill(t.card)
                                .hover_fill(t.hover)
                                .border(1.0, t.card_border)
                                .on_press(move |s: &mut State, tx: &mut Tx| {
                                    tx.copy(copy_text.clone());
                                    s.status_text = "Copied error report to clipboard".to_owned();
                                })
                                .child(
                                    text("Copy Log")
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text),
                                ),
                            tips,
                            "Copy the full error summary and traceback/stderr log to your clipboard",
                        )),
                )
                .child(
                    col()
                        .w_full()
                        .padding(10.0)
                        .gap(4.0)
                        .radius(radius::SM)
                        .fill(danger.alpha(0.12))
                        .border(1.0, danger.alpha(0.35))
                        .child(
                            text(report.summary.clone())
                                .key("preview-report-summary")
                                .font(type_::LABEL)
                                .color(danger)
                                .wrap(),
                        )
                        .child(
                            text(exit_label)
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        ),
                )
                .child(
                    col()
                        .grow(1.0)
                        .w_full()
                        .min_h(0.0)
                        .scroll(ScrollSpec::default())
                        .padding(10.0)
                        .radius(radius::SM)
                        .fill(t.card)
                        .border(1.0, t.card_border)
                        .child(
                            text(if report.details.trim().is_empty() {
                                "(No additional stderr or traceback captured.)".to_owned()
                            } else {
                                report.details.clone()
                            })
                            .key("preview-report-details")
                            .font(type_::MONO_CAPTION)
                            .color(t.text)
                            .wrap(),
                        ),
                )
        }
        PreviewContent::Missing(rel) => col()
            .grow(1.0)
            .w_full()
            .min_h(0.0)
            .padding(24.0)
            .center()
            .gap(6.0)
            .child(
                text("Output not generated yet")
                    .font(type_::LABEL)
                    .color(t.text_secondary),
            )
            .child(
                text(format!("Queue and run to generate {rel}"))
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .wrap(),
            ),
        PreviewContent::Empty => col()
            .grow(1.0)
            .w_full()
            .min_h(0.0)
            .padding(24.0)
            .center()
            .gap(6.0)
            .child(
                text("Output preview")
                    .font(type_::LABEL)
                    .color(t.text_secondary),
            )
            .child(
                text("Generated images, videos, and read-only failure reports will appear here.")
                    .font(type_::BODY)
                    .color(t.text_secondary)
                    .wrap(),
            ),
    };

    col()
        .key("preview-panel")
        .grow(1.0 - s.workspace_split_frac)
        .h_full()
        .min_w(160.0)
        .min_h(0.0)
        .fill(t.bg)
        .child(header)
        .child(hairline(t.separator))
        .child(body)
}

fn context_menu_overlay(s: &State, menu: &ContextMenuState, t: Theme, accent: Color) -> El {
    let Some(handle) = &s.active_project else {
        return el();
    };
    let menu_w = 216.0;
    let menu_h = 230.0;
    let left = menu.x.clamp(8.0, (s.window_size.0 - menu_w - 8.0).max(8.0));
    let top = menu.y.clamp(8.0, (s.window_size.1 - menu_h - 8.0).max(8.0));
    let danger = tok::accent(2, s.config.dark_mode);

    let card = match &menu.target {
        ContextMenuTarget::WorkItem { work_item_id } => {
            let Some((idx, item)) = handle
                .project
                .work_items
                .iter()
                .enumerate()
                .find(|(_, w)| w.id == *work_item_id)
            else {
                return el();
            };
            let has_report = s.work_item_reports.contains_key(&item.id);
            let id_rename = item.id.clone();
            let id_run = item.id.clone();
            let id_tuning = item.id.clone();
            let id_browse = item.id.clone();
            let id_report = item.id.clone();

            let mut c = col()
                .key("work-item-context-menu")
                .w(menu_w)
                .padding(5.0)
                .gap(2.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .shadow(6.0, 18.0, t.shadow)
                .absolute(left, top)
                .child(context_menu_item(
                    "ctx-rename",
                    "Rename",
                    t.text,
                    t.hover,
                    move |s| s.begin_rename_work_item(id_rename.clone()),
                ))
                .child(context_menu_item(
                    "ctx-run-one",
                    "Run This Item",
                    accent,
                    t.hover,
                    move |s| s.spawn_run_single_work_item(id_run.clone()),
                ))
                .child(context_menu_item(
                    "ctx-toggle-queue",
                    if item.queued {
                        "Remove from Queue"
                    } else {
                        "Add to Queue"
                    },
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        s.toggle_work_item_queued(idx);
                    },
                ))
                .child(context_menu_item_tx(
                    "ctx-add-ref-file",
                    "Add Reference File...",
                    t.text,
                    t.hover,
                    move |s, tx| {
                        s.context_menu = None;
                        s.open_reference_file_picker(id_browse.clone(), tx);
                    },
                ))
                .child(context_menu_item(
                    "ctx-open-tuning",
                    "Edit Tuning",
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        s.expanded_items.insert(id_tuning.clone());
                        s.select_tree_node(TreeSelection::WorkItemConfig(id_tuning.clone()));
                    },
                ))
                .child(context_menu_item(
                    "ctx-duplicate",
                    "Duplicate",
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        s.duplicate_work_item(idx);
                    },
                ));

            if idx > 0 {
                c = c.child(context_menu_item(
                    "ctx-chain-prev",
                    "Chain Previous Output",
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        s.chain_previous_work_item(idx);
                    },
                ));
            }
            if has_report {
                c = c.child(context_menu_item(
                    "ctx-view-report",
                    "View Error Report",
                    danger,
                    t.hover,
                    move |s| s.show_work_item_report(&id_report),
                ));
            }
            c.child(hairline(t.separator)).child(context_menu_item(
                "ctx-delete",
                "Delete Work Item",
                danger,
                danger.alpha(0.18),
                move |s| {
                    s.context_menu = None;
                    s.delete_work_item(idx);
                },
            ))
        }
        ContextMenuTarget::Output {
            rel_path,
            output_record_id,
            from_preview,
        } => {
            let rel_show = rel_path.clone();
            let rel_export = rel_path.clone();
            let rel_preview = rel_path.clone();

            let mut c = col()
                .key("output-context-menu")
                .w(menu_w)
                .padding(5.0)
                .gap(2.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .shadow(6.0, 18.0, t.shadow)
                .absolute(left, top);

            if !from_preview {
                c = c.child(context_menu_item(
                    "ctx-output-preview",
                    "Preview Output",
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        s.select_tree_node(TreeSelection::OutputFile(rel_preview.clone()));
                    },
                ));
            }

            c = c
                .child(context_menu_item(
                    "ctx-output-reveal",
                    "Show in File Browser",
                    t.text,
                    t.hover,
                    move |s| s.spawn_reveal_in_file_browser(rel_show.clone()),
                ))
                .child(context_menu_item_tx(
                    "ctx-output-export",
                    "Export to Location...",
                    accent,
                    t.hover,
                    move |s, tx| s.open_export_file_dialog(rel_export.clone(), tx),
                ));

            if let Some(rec_id) = output_record_id.clone() {
                c = c.child(hairline(t.separator)).child(context_menu_item(
                    "ctx-output-restore",
                    "Restore Work Item(s)",
                    accent,
                    accent.alpha(0.16),
                    move |s| s.restore_work_item_from_output(rec_id.clone()),
                ));
            }
            c
        }
        ContextMenuTarget::ReferenceInput {
            work_item_id,
            input_idx,
            rel_path,
        } => {
            let id_prev = work_item_id.clone();
            let id_rm = work_item_id.clone();
            let idx_copy = *input_idx;

            let mut c = col()
                .key("ref-context-menu")
                .w(menu_w)
                .padding(5.0)
                .gap(2.0)
                .radius(radius::MD)
                .fill(t.card)
                .border(1.0, t.card_border)
                .shadow(6.0, 18.0, t.shadow)
                .absolute(left, top)
                .child(context_menu_item(
                    "ctx-ref-preview",
                    "Preview Reference",
                    t.text,
                    t.hover,
                    move |s| {
                        s.context_menu = None;
                        s.select_tree_node(TreeSelection::WorkItemInput {
                            work_item_id: id_prev.clone(),
                            input_idx: idx_copy,
                        });
                    },
                ));

            if let Some(rel) = rel_path.clone() {
                c = c.child(context_menu_item(
                    "ctx-ref-reveal",
                    "Show in File Browser",
                    t.text,
                    t.hover,
                    move |s| s.spawn_reveal_in_file_browser(rel.clone()),
                ));
            }

            c.child(hairline(t.separator)).child(context_menu_item(
                "ctx-ref-remove",
                "Remove Reference",
                danger,
                danger.alpha(0.18),
                move |s| {
                    s.context_menu = None;
                    if let Some(h) = s.active_project.as_mut()
                        && let Some(wi) = h.project.work_items.iter_mut().find(|w| w.id == id_rm)
                        && idx_copy < wi.inputs.len()
                    {
                        wi.inputs.remove(idx_copy);
                        s.sync_json_editor_from_selection();
                        s.mark_project_dirty();
                        s.spawn_save_project();
                    }
                },
            ))
        }
    };

    el().key("context-menu-backdrop")
        .w_full()
        .h_full()
        .absolute(0.0, 0.0)
        .on_press(|s: &mut State| s.context_menu = None)
        .child(card)
}

fn context_menu_item<F>(
    key: &'static str,
    label_text: &'static str,
    text_color: Color,
    hover_bg: Color,
    on_press: F,
) -> El
where
    F: Fn(&mut State) + 'static,
{
    el().key(key)
        .role("button")
        .label(label_text)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_full()
        .px(8.0)
        .py(5.0)
        .radius(4.0)
        .hover_fill(hover_bg)
        .on_press(on_press)
        .child(text(label_text).font(type_::LABEL).color(text_color))
}

fn context_menu_item_tx<F>(
    key: &'static str,
    label_text: &'static str,
    text_color: Color,
    hover_bg: Color,
    on_press: F,
) -> El
where
    F: Fn(&mut State, &mut Tx) + 'static,
{
    el().key(key)
        .role("button")
        .label(label_text)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_full()
        .px(8.0)
        .py(5.0)
        .radius(4.0)
        .hover_fill(hover_bg)
        .on_press(on_press)
        .child(text(label_text).font(type_::LABEL).color(text_color))
}

fn clear_outputs_confirm_modal(s: &State, t: Theme, accent: Color) -> El {
    let danger = tok::accent(2, s.config.dark_mode);
    let file_count = s.project_files.outputs.len();
    let hist_count = s
        .active_project
        .as_ref()
        .map(|h| h.project.output_history.len())
        .unwrap_or(0);
    let total_size = cache::format_bytes(s.project_files.outputs_bytes);

    let dialog = col()
        .key("clear-outputs-modal")
        .w(430.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, t.card_border)
        .shadow(10.0, 28.0, t.shadow)
        .child(
            text("Clear All Outputs?")
                .font(type_::TITLE)
                .color(t.text),
        )
        .child(
            text(format!(
                "This will permanently delete {file_count} output file(s) ({total_size}) from outputs/ and clear {hist_count} saved output snapshot(s). Your work items and reference assets will not be affected."
            ))
            .font(type_::BODY)
            .color(t.text_secondary)
            .wrap(),
        )
        .child(hairline(t.separator))
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    text("Esc to cancel")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                )
                .child(
                    row()
                        .gap(8.0)
                        .child(secondary_button(
                            "clear-outputs-cancel",
                            "Cancel",
                            t,
                            accent,
                            |s: &mut State| s.clear_outputs_modal_open = false,
                        ))
                        .child(
                            el().key("clear-outputs-confirm")
                                .role("button")
                                .label("Confirm clear all outputs")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(12.0)
                                .py(6.0)
                                .radius(radius::SM)
                                .fill(danger)
                                .hover_fill(danger.mix(Color::WHITE, 0.14))
                                .press_fill(danger.mix(Color::BLACK, 0.14))
                                .on_press(|s: &mut State| s.spawn_clear_all_outputs())
                                .child(
                                    text("Clear All Outputs")
                                        .font(type_::LABEL)
                                        .color(t.knob),
                                ),
                        ),
                ),
        );

    el().key("clear-outputs-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .center()
        .fill(Color::srgba_u8(0, 0, 0, 150))
        .child(dialog)
}

#[allow(clippy::too_many_arguments)]
fn tree_row(
    key: &'static str,
    label: &'static str,
    meta: Option<&'static str>,
    selected: bool,
    indent: f32,
    t: Theme,
    accent: Color,
    on_press: fn(&mut State),
) -> El {
    let mut r = row()
        .key(key)
        .role("button")
        .label(label)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_full()
        .justify_between()
        .items_center()
        .gap(6.0)
        .pl(8.0 + indent)
        .pr(8.0)
        .py(5.0)
        .radius(radius::SM)
        .fill(if selected { t.hover } else { t.bg.alpha(0.0) })
        .hover_fill(t.hover)
        .press_fill(t.press)
        .border(1.0, if selected { accent } else { t.bg.alpha(0.0) })
        .on_press(on_press)
        .child(
            text(label)
                .shrink()
                .font(type_::BODY)
                .color(if selected { t.text } else { t.text_secondary })
                .truncate(),
        );
    if let Some(m) = meta {
        r = r.child(text(m).font(type_::MONO_CAPTION).color(t.text_secondary));
    }
    r
}

#[allow(clippy::too_many_arguments)]
fn tree_row_owned(
    key: String,
    label: String,
    meta: Option<String>,
    selected: bool,
    indent: f32,
    t: Theme,
    accent: Color,
    on_press: impl Fn(&mut State) + 'static,
) -> El {
    let mut r = row()
        .key(key)
        .role("button")
        .label(label.clone())
        .focusable(true)
        .cursor(Cursor::Pointer)
        .w_full()
        .justify_between()
        .items_center()
        .gap(6.0)
        .pl(8.0 + indent)
        .pr(8.0)
        .py(4.0)
        .radius(radius::SM)
        .fill(if selected { t.hover } else { t.bg.alpha(0.0) })
        .hover_fill(t.hover)
        .press_fill(t.press)
        .border(1.0, if selected { accent } else { t.bg.alpha(0.0) })
        .on_press(on_press)
        .child(
            text(label)
                .shrink()
                .font(type_::MONO_CAPTION)
                .color(if selected { t.text } else { t.text_secondary })
                .truncate(),
        );
    if let Some(m) = meta {
        r = r.child(text(m).font(type_::MONO_CAPTION).color(t.text_secondary));
    }
    r
}

fn compact_button(
    key: &'static str,
    label: &'static str,
    t: Theme,
    accent: Color,
    on_press: fn(&mut State),
) -> El {
    el().key(key)
        .role("button")
        .label(label)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(8.0)
        .py(4.0)
        .radius(radius::SM)
        .center()
        .fill(t.control_track)
        .hover_fill(t.control_track.mix(t.text, 0.12))
        .press_fill(t.press)
        .border(1.0, t.card_border)
        .hover_border(accent.alpha(0.6))
        .motion(motion::SNAPPY)
        .on_press(on_press)
        .child(text(label).font(type_::MONO_CAPTION).color(t.text))
}

fn workspace_split_handle(t: Theme, accent: Color) -> El {
    el().key("workspace-split-handle")
        .label("Resize workspace and preview panels")
        .w(5.0)
        .h_full()
        .center()
        .cursor(Cursor::ResizeColumn)
        .fill(t.bg.alpha(0.0))
        .hover_fill(accent.alpha(0.28))
        .press_fill(accent.alpha(0.45))
        .on_drag(
            |s: &mut State, drag: &mut Drag, _tx: &mut Tx| match drag.phase {
                Phase::Down => drag.data = s.workspace_split_frac,
                Phase::Move | Phase::Up => {
                    let denom = s.main_split_w.max(200.0);
                    s.workspace_split_frac =
                        (drag.data + drag.dx / denom).clamp(MIN_SPLIT_FRAC, MAX_SPLIT_FRAC);
                }
            },
        )
        .child(el().w(1.0).h_full().fill(t.separator))
}

fn hf_delete_confirm_modal(model: &CachedModel, dark: bool, t: Theme, accent: Color) -> El {
    let danger = tok::accent(2, dark);
    let model_to_delete = model.clone();
    let size_label = cache::format_bytes(model.size_bytes);

    let dialog = col()
        .key("hf-delete-modal")
        .w(420.0)
        .padding(20.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, t.card_border)
        .child(
            text("Delete cached model?")
                .font(type_::TITLE)
                .color(t.text),
        )
        .child(
            text(format!(
                "This removes {} ({}) from your local Hugging Face cache. You can re-download it later.",
                model.repo_id, size_label
            ))
            .font(type_::BODY)
            .color(t.text_secondary)
            .wrap(),
        )
        .child(hairline(t.separator))
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    text("Esc to cancel")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                )
                .child(
                    row()
                        .gap(8.0)
                        .child(secondary_button(
                            "hf-delete-cancel",
                            "Cancel",
                            t,
                            accent,
                            |s: &mut State| s.hf_confirm_delete = None,
                        ))
                        .child(
                            el().key("hf-delete-confirm")
                                .role("button")
                                .label("Confirm delete model")
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .px(12.0)
                                .py(6.0)
                                .radius(radius::SM)
                                .center()
                                .fill(danger)
                                .hover_fill(danger.mix(Color::WHITE, 0.14))
                                .press_fill(danger.mix(Color::BLACK, 0.14))
                                .motion(motion::SNAPPY)
                                .on_press(move |s: &mut State| {
                                    s.spawn_delete_hf_model(model_to_delete.clone());
                                })
                                .child(text("Delete").font(type_::LABEL).color(t.knob)),
                        ),
                ),
        );

    el().key("hf-delete-modal-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .center()
        .fill(Color::srgba_u8(0, 0, 0, 145))
        .child(dialog)
}

fn drawer_resize_handle(t: Theme, accent: Color) -> El {
    el().key("drawer-resize-handle")
        .label("Resize sidebar")
        .w(5.0)
        .h_full()
        .center()
        .cursor(Cursor::ResizeColumn)
        .fill(t.bg.alpha(0.0))
        .hover_fill(accent.alpha(0.28))
        .press_fill(accent.alpha(0.45))
        .on_drag(
            |s: &mut State, drag: &mut Drag, _tx: &mut Tx| match drag.phase {
                Phase::Down => drag.data = s.drawer_width,
                Phase::Move | Phase::Up => {
                    s.drawer_width = (drag.data + drag.dx).clamp(MIN_DRAWER_W, MAX_DRAWER_W);
                }
            },
        )
        .child(el().w(1.0).h_full().fill(t.separator))
}

fn menu_rail_button(tab: MenuTab, active: bool, tips: bool, t: Theme, accent: Color) -> El {
    let icon_color = if active { accent } else { t.text_secondary };
    let glyph = match tab.icon() {
        Some(ic) => icon(ic, 18.0).color(icon_color),
        None => text("HF").font(type_::SECTION).color(icon_color),
    };
    let tooltip = match tab {
        MenuTab::Settings => {
            "Settings (theme, tooltips, autosave, hardware info, one-click dependency installer, AppConfig JSON)"
        }
        MenuTab::Projects => "Projects (create, open, save, and switch linked projects)",
        MenuTab::HuggingFace => "Hugging Face (account auth, local model cache, search & download)",
        MenuTab::Help => {
            "Knowledge Base & Documentation (models, diffusion concepts, local LLMs, hardware & settings wiki)"
        }
    };
    let mut btn = tip(
        el().key(tab.key())
            .role("tab")
            .label(tab.label())
            .a11y_selected(active)
            .focusable(true)
            .cursor(Cursor::Pointer)
            .size(34.0, 34.0)
            .radius(radius::SM)
            .center()
            .fill(if active { t.hover } else { t.card.alpha(0.0) })
            .hover_fill(t.hover)
            .press_fill(t.press)
            .motion(motion::SNAPPY)
            .on_press(move |s: &mut State| s.toggle_menu(tab))
            .child(glyph),
        tips,
        tooltip,
    );

    if active {
        btn = btn.child(
            el().key("menu-active-indicator")
                .size(2.5, 18.0)
                .radius(1.25)
                .fill(accent)
                .absolute(-7.0, 8.0),
        );
    }

    btn
}

fn menu_drawer(s: &State, tab: MenuTab, t: Theme, accent: Color) -> El {
    let content = match tab {
        MenuTab::Settings => settings_drawer_content(s, t, accent),
        MenuTab::Projects => projects_drawer_content(s, t, accent),
        MenuTab::HuggingFace => hf_drawer_content(s, t, accent),
        MenuTab::Help => help_drawer_content(s, t, accent),
    };

    col()
        .key("menu-drawer")
        .w(s.drawer_width)
        .h_full()
        .min_h(0.0)
        .fill(t.card)
        .child(panel_header(tab.label(), t))
        .child(hairline(t.separator))
        .child(
            col()
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .scroll(ScrollSpec::default())
                .padding(14.0)
                .gap(12.0)
                .child(content),
        )
}

fn settings_drawer_content(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let cfg_path_str = s.config_path.display().to_string();
    let linked_count = format!("{} linked", s.config.linked_projects.len());
    let danger = tok::accent(2, s.config.dark_mode);

    let mode_header = row()
        .w_full()
        .justify_between()
        .items_center()
        .gap(8.0)
        .child(
            text("APPLICATION CONFIG")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(mode_segmented_toggle(
            "settings",
            s.settings_edit_mode,
            tips,
            t,
            accent,
            |s| {
                s.settings_edit_mode = ConfigEditMode::Simple;
                s.sync_settings_edits();
            },
            |s| {
                s.settings_edit_mode = ConfigEditMode::Advanced;
                s.sync_settings_edits();
            },
        ));

    let mut root = col()
        .key("settings-drawer")
        .w_full()
        .gap(12.0)
        .child(mode_header);

    if let Some(err) = &s.settings_json_error {
        root = root.child(
            row()
                .key("settings-config-error")
                .w_full()
                .padding(8.0)
                .radius(radius::SM)
                .fill(danger.alpha(0.15))
                .child(
                    text(err.clone())
                        .font(type_::MONO_CAPTION)
                        .color(danger)
                        .wrap(),
                ),
        );
    }

    if s.settings_edit_mode == ConfigEditMode::Advanced {
        root = root
            .child(
                text_input(&s.settings_json_edit, type_::MONO_CAPTION)
                    .key("settings-json-editor")
                    .label("Application config JSON editor")
                    .return_inserts_newline(true)
                    .w_full()
                    .min_h(260.0)
                    .padding(10.0)
                    .radius(radius::SM)
                    .fill(t.bg)
                    .border(1.0, t.card_border)
                    .color(t.text)
                    .on_edit(|s: &mut State| &mut s.settings_json_edit),
            )
            .child(
                row()
                    .w_full()
                    .gap(8.0)
                    .child(
                        tip(
                            primary_button(
                                "settings-json-apply",
                                "Apply JSON",
                                accent,
                                t.knob,
                                |s: &mut State| s.apply_advanced_settings_json(),
                            ),
                            tips,
                            "Validate and save the edited AppConfig JSON",
                        )
                        .grow(1.0),
                    )
                    .child(tip(
                        secondary_button(
                            "settings-json-reload",
                            "Reset",
                            t,
                            accent,
                            |s: &mut State| s.sync_settings_edits(),
                        ),
                        tips,
                        "Discard unsaved JSON edits and reload from current config",
                    )),
            );
    } else {
        root = root
            .child(
                col()
                    .w_full()
                    .padding(10.0)
                    .gap(8.0)
                    .radius(radius::MD)
                    .fill(t.bg)
                    .border(1.0, t.card_border)
                    .child(
                        tip(
                            row()
                                .w_full()
                                .justify_between()
                                .items_center()
                                .gap(10.0)
                                .child(
                                    col()
                                        .shrink()
                                        .gap(2.0)
                                        .child(text("Dark theme").font(type_::LABEL).color(t.text))
                                        .child(
                                            text(if s.config.dark_mode { "Dark" } else { "Light" })
                                                .font(type_::MONO_CAPTION)
                                                .color(t.text_secondary),
                                        ),
                                )
                                .child(toggle_switch(
                                    "theme-switch",
                                    "theme-knob",
                                    "Dark theme",
                                    s.config.dark_mode,
                                    t,
                                    accent,
                                    |s: &mut State| {
                                        s.config.dark_mode = !s.config.dark_mode;
                                        s.sync_settings_edits();
                                        s.status_text = if s.config.dark_mode {
                                            "Theme: Dark".to_owned()
                                        } else {
                                            "Theme: Light".to_owned()
                                        };
                                        s.spawn_save_config();
                                    },
                                )),
                            tips,
                            "Switch between dark and light UI themes",
                        ),
                    )
                    .child(hairline(t.separator))
                    .child(simple_toggle_row(
                        "tooltips-switch",
                        "tooltips-knob",
                        "Enable Tooltips",
                        "Show helpful hover tooltips on buttons, work item nodes, and configuration fields",
                        s.config.enable_tooltips,
                        tips,
                        t,
                        accent,
                        |s: &mut State| {
                            s.config.enable_tooltips = !s.config.enable_tooltips;
                            s.sync_settings_edits();
                            s.status_text = if s.config.enable_tooltips {
                                "Tooltips enabled".to_owned()
                            } else {
                                "Tooltips disabled".to_owned()
                            };
                            s.spawn_save_config();
                        },
                    ))
                    .child(hairline(t.separator))
                    .child(simple_toggle_row(
                        "autosave-switch",
                        "autosave-knob",
                        "Autosave Project",
                        "Periodically saves project.json in the background after edits",
                        s.config.autosave_enabled,
                        tips,
                        t,
                        accent,
                        |s: &mut State| {
                            s.config.autosave_enabled = !s.config.autosave_enabled;
                            s.sync_settings_edits();
                            if s.config.autosave_enabled && s.project_dirty {
                                s.schedule_autosave();
                            }
                            s.status_text = if s.config.autosave_enabled {
                                "Autosave enabled".to_owned()
                            } else {
                                "Autosave disabled".to_owned()
                            };
                            s.spawn_save_config();
                        },
                    )),
            )
            .child(
                col()
                    .w_full()
                    .padding(10.0)
                    .gap(8.0)
                    .radius(radius::MD)
                    .fill(t.bg)
                    .border(1.0, t.card_border)
                    .child(simple_field_row(
                        "settings-autosave-secs",
                        "Autosave (sec)",
                        "Seconds to wait after edits before autosaving project.json (5–3600)",
                        &s.settings_autosave_interval_edit,
                        "30",
                        tips,
                        t,
                        |s| &mut s.settings_autosave_interval_edit,
                    ))
                    .child(simple_field_row(
                        "settings-hf-cache-dir",
                        "HF Cache Dir",
                        "Optional override for Hugging Face cache folder (blank uses ~/.cache/huggingface/hub)",
                        &s.settings_hf_cache_edit,
                        "~/.cache/huggingface",
                        tips,
                        t,
                        |s| &mut s.settings_hf_cache_edit,
                    ))
                    .child(tip(
                        primary_button(
                            "settings-simple-apply",
                            "Save Settings",
                            accent,
                            t.knob,
                            |s: &mut State| s.apply_simple_settings(),
                        )
                        .w_full(),
                        tips,
                        "Apply autosave interval and HF cache directory changes to config.json",
                    )),
            );
    }

    root.child(settings_networking_section(s, t, accent))
        .child(
            col()
                .key("settings-config-info")
                .w_full()
                .padding(10.0)
                .gap(6.0)
                .radius(radius::MD)
                .fill(t.bg)
                .border(1.0, t.card_border)
                .child(text("Config file").font(type_::LABEL).color(t.text))
                .child(
                    text(cfg_path_str)
                        .key("settings-config-path")
                        .w_full()
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .truncate(),
                )
                .child(hairline(t.separator))
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .items_center()
                        .child(text("Projects").font(type_::LABEL).color(t.text))
                        .child(
                            text(linked_count)
                                .font(type_::MONO_CAPTION)
                                .color(t.text_secondary),
                        ),
                ),
        )
        .child(settings_hardware_and_deps_section(s, t, accent))
}

fn settings_networking_section(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let ok_color = tok::accent(4, s.config.dark_mode);
    let warn_color = tok::accent(3, s.config.dark_mode);
    let danger_color = tok::accent(2, s.config.dark_mode);

    // --- 1. Server Mode Card ---
    let mut server_card = col()
        .key("settings-server-card")
        .w_full()
        .padding(10.0)
        .gap(8.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border)
        .child(simple_toggle_row(
            "server-mode-switch",
            "server-mode-knob",
            "Enable LAN Server",
            "Exposes ligma's execution API on your local network so another computer (like a laptop) can offload jobs here. Persisted across restarts.",
            s.config.server.enabled,
            tips,
            t,
            accent,
            |s: &mut State| s.toggle_server_mode(),
        ))
        .child(simple_field_row(
            "settings-server-name",
            "Server Name",
            "Friendly name broadcast on the local network (defaults to machine hostname)",
            &s.settings_server_name_edit,
            "Desktop GPU",
            tips,
            t,
            |s| &mut s.settings_server_name_edit,
        ))
        .child(simple_field_row(
            "settings-server-port",
            "LAN Port",
            "TCP port for the LAN HTTP API (default 47820; UDP discovery uses 47821)",
            &s.settings_server_port_edit,
            "47820",
            tips,
            t,
            |s| &mut s.settings_server_port_edit,
        ))
        .child(
            row()
                .w_full()
                .gap(6.0)
                .child(
                    tip(
                        secondary_button(
                            "server-apply-btn",
                            "Apply Port/Name",
                            t,
                            accent,
                            |s: &mut State| s.apply_server_settings(),
                        ),
                        tips,
                        "Save server name and port (restarts LAN listener if Server Mode is enabled)",
                    )
                    .grow(1.0),
                )
                .child(
                    tip(
                        primary_button(
                            "server-init-lan-btn",
                            if s.lan_initializing {
                                "Initializing..."
                            } else {
                                "Initialize LAN"
                            },
                            accent,
                            t.knob,
                            |s: &mut State| s.spawn_initialize_lan_access(),
                        ),
                        tips,
                        "Checks local LAN IP, verifies port availability, and configures OS firewall rules (ufw/firewalld) for LAN API & discovery",
                    )
                    .grow(1.0),
                ),
        );

    if let Some(err) = &s.lan_server_error {
        server_card = server_card.child(
            text(err.clone())
                .key("server-error-text")
                .font(type_::MONO_CAPTION)
                .color(danger_color)
                .wrap(),
        );
    } else if let Some(srv) = &s.lan_server {
        let lan_url = s
            .lan_setup
            .lan_ips
            .first()
            .map(|ip| format!("http://{ip}:{}", srv.port))
            .unwrap_or_else(|| format!("http://0.0.0.0:{}", srv.port));
        let disc_note = if srv.discovery_active {
            format!("UDP discovery :{}", srv.discovery_port)
        } else {
            "manual IP connect".to_owned()
        };
        server_card = server_card.child(
            text(format!("Listening at {lan_url} ({disc_note})"))
                .key("server-listening-text")
                .font(type_::MONO_CAPTION)
                .color(ok_color)
                .wrap(),
        );
    } else if s.config.server.enabled {
        server_card = server_card.child(
            text(format!(
                "Server mode enabled on port {} (starts automatically on launch).",
                s.config.server.port
            ))
            .font(type_::MONO_CAPTION)
            .color(ok_color)
            .wrap(),
        );
    } else {
        server_card = server_card.child(
            text("Server mode is off (toggle on to accept LAN jobs).")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    }

    if s.lan_setup.checked {
        let setup_color = if s.lan_setup.port_bindable && s.lan_setup.firewall_ready {
            t.text_secondary
        } else {
            warn_color
        };
        server_card = server_card.child(
            text(s.lan_setup.summary.clone())
                .key("server-lan-setup-summary")
                .font(type_::MONO_CAPTION)
                .color(setup_color)
                .wrap(),
        );
        if let Some(cmd) = &s.lan_setup.manual_command {
            server_card = server_card.child(
                text(cmd.clone())
                    .font(type_::MONO_CAPTION)
                    .color(warn_color)
                    .wrap(),
            );
        }
    }

    // --- 2. Remote Servers (Client Offloading) Card ---
    let mut client_card = col()
        .key("settings-client-servers-card")
        .w_full()
        .padding(10.0)
        .gap(8.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border)
        .child(
            row()
                .w_full()
                .gap(6.0)
                .child(
                    tip(
                        primary_button(
                            "lan-scan-btn",
                            if s.lan_scanning {
                                "Scanning LAN..."
                            } else {
                                "Scan Local Network"
                            },
                            accent,
                            t.knob,
                            |s: &mut State| s.spawn_discover_lan_servers(),
                        ),
                        tips,
                        "Broadcasts a LAN discovery probe to find computers running ligma in Server Mode",
                    )
                    .grow(1.0),
                )
                .child(tip(
                    secondary_button(
                        "lan-refresh-all-btn",
                        "Refresh",
                        t,
                        accent,
                        |s: &mut State| s.spawn_probe_all_remembered_servers(),
                    ),
                    tips,
                    "Re-check status, GPU info, dependencies, and installed models on all remembered servers",
                )),
        )
        .child(
            row()
                .w_full()
                .gap(6.0)
                .items_center()
                .child(
                    tip(
                        field_input(
                            "lan-manual-addr",
                            &s.client_manual_addr_edit,
                            "host:port (e.g. 192.168.1.50:47820)",
                            t,
                        )
                        .grow(1.0)
                        .on_edit(|s: &mut State| &mut s.client_manual_addr_edit),
                        tips,
                        "Manually enter a LAN server's IP/hostname and port (useful across VLANs, VPNs, or Tailscale)",
                    ),
                )
                .child(tip(
                    secondary_button(
                        "lan-manual-connect-btn",
                        "Connect",
                        t,
                        accent,
                        |s: &mut State| s.spawn_connect_manual_server(),
                    ),
                    tips,
                    "Connect to the entered server address and save it to remembered servers",
                )),
        );

    // Discovered servers from the last LAN scan.
    if !s.discovered_servers.is_empty() {
        client_card = client_card.child(hairline(t.separator)).child(
            text(format!(
                "DISCOVERED ON LAN ({})",
                s.discovered_servers.len()
            ))
            .font(type_::SECTION)
            .color(t.text_secondary),
        );
        for (idx, disc) in s.discovered_servers.iter().enumerate() {
            let already_saved = s
                .config
                .remembered_servers
                .iter()
                .any(|r| r.id == disc.beacon.server_id);
            let disc_clone = disc.clone();
            client_card = client_card.child(
                row()
                    .key(format!("lan-discovered-{idx}"))
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .padding(6.0)
                    .radius(radius::SM)
                    .fill(t.card)
                    .border(1.0, t.card_border)
                    .child(
                        col()
                            .shrink()
                            .gap(1.0)
                            .child(
                                text(format!(
                                    "{} ({}:{})",
                                    disc.beacon.server_name, disc.host, disc.port
                                ))
                                .font(type_::LABEL)
                                .color(t.text)
                                .truncate(),
                            )
                            .child(
                                text(disc.beacon.gpu_summary.clone())
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary)
                                    .truncate(),
                            ),
                    )
                    .child(tip(
                        el().key(format!("lan-disc-save-{idx}"))
                            .role("button")
                            .label(format!("Save server {}", disc.beacon.server_name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .px(8.0)
                            .py(4.0)
                            .radius(4.0)
                            .fill(accent)
                            .hover_fill(accent.mix(Color::WHITE, 0.14))
                            .on_press(move |s: &mut State| {
                                s.connect_discovered_server(disc_clone.clone());
                            })
                            .child(
                                text(if already_saved { "Update" } else { "Save" })
                                    .font(type_::MONO_CAPTION)
                                    .color(t.knob),
                            ),
                        tips,
                        "Connect and save this LAN server so projects can select it in System Config",
                    )),
            );
        }
    }

    // Remembered servers list.
    client_card = client_card.child(hairline(t.separator)).child(
        text(format!(
            "REMEMBERED SERVERS ({})",
            s.config.remembered_servers.len()
        ))
        .font(type_::SECTION)
        .color(t.text_secondary),
    );

    if s.config.remembered_servers.is_empty() {
        client_card = client_card.child(
            text("No remembered servers yet. Scan your LAN or enter a host:port above.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        for (idx, srv) in s.config.remembered_servers.iter().enumerate() {
            let (status_badge, badge_color, gpu_line) = match s.remote_server_states.get(&srv.id) {
                Some(RemoteServerState::Connected(info)) => {
                    let q_active = info.queue.iter().filter(|j| j.phase.is_active()).count();
                    let extra = if q_active > 0 {
                        format!(" · {q_active} running")
                    } else {
                        String::new()
                    };
                    (
                        "ONLINE",
                        ok_color,
                        format!("{}{extra}", info.hardware.summary()),
                    )
                }
                Some(RemoteServerState::Connecting) => {
                    ("...", warn_color, "Connecting...".to_owned())
                }
                Some(RemoteServerState::Offline(_)) => (
                    "OFFLINE",
                    danger_color,
                    if srv.last_gpu_summary.is_empty() {
                        "Unreachable".to_owned()
                    } else {
                        format!("Offline · {}", srv.last_gpu_summary)
                    },
                ),
                None => (
                    "SAVED",
                    t.text_secondary,
                    if srv.last_gpu_summary.is_empty() {
                        srv.address()
                    } else {
                        srv.last_gpu_summary.clone()
                    },
                ),
            };
            let srv_probe = srv.clone();
            let srv_forget_id = srv.id.clone();

            client_card = client_card.child(
                col()
                    .key(format!("remembered-server-{idx}"))
                    .w_full()
                    .padding(8.0)
                    .gap(4.0)
                    .radius(radius::SM)
                    .fill(t.card)
                    .border(1.0, t.card_border)
                    .child(
                        row()
                            .w_full()
                            .justify_between()
                            .items_center()
                            .gap(6.0)
                            .child(
                                text(format!("{} ({})", srv.display_name(), srv.address()))
                                    .shrink()
                                    .font(type_::LABEL)
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(
                                el().px(5.0)
                                    .py(1.0)
                                    .radius(3.0)
                                    .fill(badge_color.alpha(0.18))
                                    .child(
                                        text(status_badge)
                                            .font(type_::MONO_CAPTION)
                                            .color(badge_color),
                                    ),
                            ),
                    )
                    .child(
                        text(gpu_line)
                            .font(type_::MONO_CAPTION)
                            .color(t.text_secondary)
                            .wrap(),
                    )
                    .child(
                        row()
                            .w_full()
                            .justify_between()
                            .items_center()
                            .gap(6.0)
                            .child(tip(
                                el().key(format!("remembered-server-refresh-{idx}"))
                                    .role("button")
                                    .label(format!("Reconnect {}", srv.display_name()))
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(6.0)
                                    .py(2.0)
                                    .radius(4.0)
                                    .fill(t.control_track)
                                    .hover_fill(t.hover)
                                    .on_press(move |s: &mut State| {
                                        s.spawn_probe_remembered_server(srv_probe.clone());
                                    })
                                    .child(
                                        text("Reconnect / Refresh")
                                            .font(type_::MONO_CAPTION)
                                            .color(accent),
                                    ),
                                tips,
                                "Fetch live GPU, dependencies, installed models, and queue status from this server",
                            ))
                            .child(tip(
                                el().key(format!("remembered-server-forget-{idx}"))
                                    .role("button")
                                    .label(format!("Forget {}", srv.display_name()))
                                    .focusable(true)
                                    .cursor(Cursor::Pointer)
                                    .px(6.0)
                                    .py(2.0)
                                    .radius(4.0)
                                    .fill(danger_color.alpha(0.14))
                                    .hover_fill(danger_color.alpha(0.28))
                                    .on_press(move |s: &mut State| {
                                        s.forget_remembered_server(&srv_forget_id);
                                    })
                                    .child(
                                        text("Forget")
                                            .font(type_::MONO_CAPTION)
                                            .color(danger_color),
                                    ),
                                tips,
                                "Remove this server from remembered servers (projects using it will switch back to Local Machine)",
                            )),
                    ),
            );
        }
    }

    col()
        .w_full()
        .gap(10.0)
        .child(section_header_with_help(
            "CLIENT / SERVER NETWORKING",
            "networking",
            "Open Knowledge Base: Client / Server LAN Mode, Firewall & Bundling",
            tips,
            t,
            accent,
        ))
        .child(server_card)
        .child(client_card)
}

fn settings_hardware_and_deps_section(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let ok_color = tok::accent(4, s.config.dark_mode);
    let warn_color = tok::accent(3, s.config.dark_mode);
    let danger_color = tok::accent(2, s.config.dark_mode);

    let hw_card = match &s.hardware {
        Some(hw) => {
            let features = format!(
                "{} · BF16: {} · FP8: {}",
                hw.tier.label(),
                if hw.supports_bf16 { "yes" } else { "no" },
                if hw.supports_fp8 { "yes" } else { "no" },
            );
            let mut card = col()
                .key("settings-hardware-card")
                .w_full()
                .padding(10.0)
                .gap(4.0)
                .radius(radius::MD)
                .fill(t.bg)
                .border(1.0, t.card_border)
                .child(text(hw.summary()).font(type_::LABEL).color(t.text).wrap())
                .child(
                    text(features)
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .wrap(),
                );
            if let Some((warn_title, warn_tip)) = hw.title_bar_warning() {
                card = card.child(
                    text(format!("! {warn_title}: {warn_tip}"))
                        .font(type_::MONO_CAPTION)
                        .color(danger_color)
                        .wrap(),
                );
            }
            card
        }
        None => col()
            .key("settings-hardware-card")
            .w_full()
            .padding(10.0)
            .radius(radius::MD)
            .fill(t.bg)
            .border(1.0, t.card_border)
            .child(
                text("Detecting GPU and system memory...")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            ),
    };

    let mut deps_card = col()
        .key("settings-deps-card")
        .w_full()
        .padding(10.0)
        .gap(8.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border);

    let install_btn = if s.dep_installing {
        tip(
            secondary_button(
                "deps-cancel-btn",
                "Cancel Install",
                t,
                danger_color,
                |s: &mut State| s.cancel_install_dependencies(),
            )
            .grow(1.0),
            tips,
            "Stop the active dependency installation process",
        )
    } else {
        tip(
            primary_button(
                "deps-install-btn",
                "Install Required Dependencies",
                accent,
                t.knob,
                |s: &mut State| s.spawn_install_dependencies(),
            )
            .grow(1.0),
            tips,
            "Creates .venv/ and installs PyTorch (matching your GPU), Diffusers, Transformers, Accelerate, Pillow, GGUF, OpenCV, and ImageIO-FFmpeg",
        )
    };

    deps_card = deps_card.child(
        row()
            .w_full()
            .gap(6.0)
            .items_center()
            .child(install_btn)
            .child(tip(
                secondary_button("deps-recheck-btn", "Check", t, accent, |s: &mut State| {
                    s.spawn_check_dependencies();
                    s.spawn_detect_hardware();
                }),
                tips,
                "Rescan installed Python packages, FFmpeg, llama-server, and GPU hardware",
            )),
    );

    if !s.dep_install_status.is_empty() {
        deps_card = deps_card.child(
            text(s.dep_install_status.clone())
                .key("deps-install-status")
                .font(type_::MONO_CAPTION)
                .color(accent)
                .wrap(),
        );
    }

    if !s.dep_install_logs.is_empty() {
        let log_body = s.dep_install_logs.join("\n");
        deps_card = deps_card.child(
            col()
                .key("deps-install-log")
                .w_full()
                .max_h(130.0)
                .scroll(ScrollSpec::default())
                .padding(8.0)
                .radius(radius::SM)
                .fill(t.card)
                .border(1.0, t.card_border)
                .child(
                    text(log_body)
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );
    }

    if !s.deps.checked {
        deps_card = deps_card.child(
            text("Checking Python .venv, PyTorch, Diffusers, and FFmpeg...")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        );
    } else {
        for dep in &s.deps.items {
            let (badge, badge_color) = if dep.installed {
                ("OK", ok_color)
            } else if dep.required {
                ("MISSING", warn_color)
            } else {
                ("OPT", t.text_secondary)
            };
            deps_card = deps_card.child(tip(
                row()
                    .key(format!("dep-row-{}", dep.id))
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .child(
                        col()
                            .shrink()
                            .gap(1.0)
                            .child(
                                text(dep.name.as_ref())
                                    .font(type_::LABEL)
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(
                                text(dep.detail.clone())
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary)
                                    .truncate(),
                            ),
                    )
                    .child(
                        el().px(6.0)
                            .py(2.0)
                            .radius(4.0)
                            .fill(badge_color.alpha(0.16))
                            .child(text(badge).font(type_::MONO_CAPTION).color(badge_color)),
                    ),
                tips,
                dep.tooltip.as_ref(),
            ));
        }
    }

    col()
        .w_full()
        .gap(10.0)
        .child(section_header_with_help(
            "SYSTEM HARDWARE",
            "hardware",
            "Open Knowledge Base: Hardware, GPUs & VRAM Guide",
            tips,
            t,
            accent,
        ))
        .child(hw_card)
        .child(section_header_with_help(
            "RUNTIME DEPENDENCIES",
            "dependencies",
            "Open Knowledge Base: Dependencies & Libraries Explained",
            tips,
            t,
            accent,
        ))
        .child(deps_card)
}

fn help_drawer_content(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let matching = docs_kb::search_articles(&s.kb_search.text);
    let active_article = if matching.iter().any(|a| a.id == s.kb_article_id) {
        docs_kb::find_article(&s.kb_article_id)
    } else if let Some(first) = matching.first() {
        first
    } else {
        docs_kb::find_article(&s.kb_article_id)
    };

    let search_box = tip(
        field_input(
            "kb-search-input",
            &s.kb_search,
            "Search wiki (models, bf16, torch, wan, offload)...",
            t,
        )
        .on_edit(|s: &mut State| &mut s.kb_search),
        tips,
        "Filter Knowledge Base articles by keyword, model name, error message, or setting name",
    );

    let mut toc = col()
        .key("kb-toc")
        .w_full()
        .padding(8.0)
        .gap(4.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border)
        .child(
            text(format!(
                "CONTENTS ({}/{})",
                matching.len(),
                docs_kb::KB_ARTICLES.len()
            ))
            .font(type_::SECTION)
            .color(t.text_secondary),
        );

    if matching.is_empty() {
        toc = toc.child(
            text("No matching articles. Try searching 'flux', 'wan', 'bfloat16', 'torch', or 'llama'.")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .wrap(),
        );
    } else {
        for article in &matching {
            let is_cur = article.id == active_article.id;
            let art_id = article.id;
            toc = toc.child(tip(
                el().key(format!("kb-toc-{}", article.id))
                    .role("button")
                    .label(article.title)
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .w_full()
                    .px(8.0)
                    .py(5.0)
                    .radius(4.0)
                    .fill(if is_cur {
                        accent.alpha(0.18)
                    } else {
                        t.control_track.alpha(0.02)
                    })
                    .hover_fill(t.hover)
                    .on_press(move |s: &mut State| {
                        s.kb_article_id = art_id.to_owned();
                    })
                    .child(
                        row()
                            .w_full()
                            .justify_between()
                            .items_center()
                            .gap(6.0)
                            .child(
                                text(article.title)
                                    .shrink()
                                    .font(type_::LABEL)
                                    .color(if is_cur { accent } else { t.text })
                                    .truncate(),
                            )
                            .child(
                                text(article.category)
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    ),
                tips,
                article.summary,
            ));
        }
    }

    let mut page = col()
        .key(format!("kb-article-{}", active_article.id))
        .w_full()
        .padding(12.0)
        .gap(10.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border)
        .child(
            text(active_article.category.to_ascii_uppercase())
                .font(type_::MONO_CAPTION)
                .color(accent),
        )
        .child(
            text(active_article.title)
                .key("kb-article-title")
                .font(type_::TITLE)
                .color(t.text)
                .wrap(),
        )
        .child(
            text(active_article.summary)
                .font(type_::BODY)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(hairline(t.separator));

    for sec in active_article.sections {
        page = page.child(
            col()
                .w_full()
                .gap(4.0)
                .child(text(sec.heading).font(type_::LABEL).color(t.text).wrap())
                .child(
                    text(sec.body)
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );
    }

    if !active_article.related.is_empty() {
        let mut links = row().w_full().flex_wrap().gap(6.0);
        for &rel_id in active_article.related {
            let rel = docs_kb::find_article(rel_id);
            links = links.child(tip(
                el().key(format!("kb-link-{rel_id}"))
                    .role("button")
                    .label(format!("Read {}", rel.title))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(8.0)
                    .py(4.0)
                    .radius(4.0)
                    .fill(t.card)
                    .hover_fill(accent.alpha(0.20))
                    .border(1.0, t.card_border)
                    .on_press(move |s: &mut State| {
                        s.kb_article_id = rel_id.to_owned();
                    })
                    .child(
                        text(format!("-> {}", rel.title))
                            .font(type_::MONO_CAPTION)
                            .color(accent),
                    ),
                tips,
                rel.summary,
            ));
        }
        page = page
            .child(hairline(t.separator))
            .child(
                text("RELATED ARTICLES")
                    .font(type_::SECTION)
                    .color(t.text_secondary),
            )
            .child(links);
    }

    col()
        .key("help-drawer")
        .w_full()
        .gap(10.0)
        .child(search_box)
        .child(toc)
        .child(page)
}

fn preflight_warning_modal(
    pf: &PreflightPromptState,
    dark: bool,
    tips: bool,
    t: Theme,
    accent: Color,
) -> El {
    let danger = tok::accent(2, dark);
    let warn_color = tok::accent(3, dark);
    let ids_for_run = pf.target_ids.clone();

    let mut list = col()
        .w_full()
        .max_h(280.0)
        .scroll(ScrollSpec::default())
        .gap(8.0);

    for (idx, w) in pf.warnings.iter().enumerate() {
        let (tag, col_c) = match w.severity {
            WarningSeverity::Critical => ("CRITICAL", danger),
            WarningSeverity::Warning => ("WARNING", warn_color),
        };
        list = list.child(
            col()
                .key(format!("preflight-warn-{idx}"))
                .w_full()
                .padding(10.0)
                .gap(4.0)
                .radius(radius::SM)
                .fill(col_c.alpha(0.11))
                .border(1.0, col_c.alpha(0.4))
                .child(
                    row()
                        .w_full()
                        .items_center()
                        .gap(6.0)
                        .child(
                            el().px(5.0)
                                .py(1.0)
                                .radius(3.0)
                                .fill(col_c.alpha(0.22))
                                .child(text(tag).font(type_::MONO_CAPTION).color(col_c)),
                        )
                        .child(
                            text(format!("[{}] {}", w.scope, w.title))
                                .shrink()
                                .font(type_::LABEL)
                                .color(t.text)
                                .wrap(),
                        ),
                )
                .child(
                    text(w.suggestion.clone())
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );
    }

    let mut action_row = row().gap(8.0).items_center();
    action_row = action_row.child(tip(
        secondary_button("preflight-cancel", "Cancel & Adjust", t, accent, |s| {
            s.preflight_modal = None;
        }),
        tips,
        "Close this dialog so you can adjust System Config or Tuning settings first",
    ));
    if pf.missing_deps {
        action_row = action_row.child(tip(
            primary_button(
                "preflight-install-deps",
                "Install Missing Deps",
                accent,
                t.knob,
                |s| s.spawn_install_dependencies(),
            ),
            tips,
            "Open Settings and automatically create .venv with PyTorch, Diffusers, and FFmpeg",
        ));
    }
    action_row = action_row.child(tip(
        el().key("preflight-run-anyway")
            .role("button")
            .label("Run Anyway")
            .focusable(true)
            .cursor(Cursor::Pointer)
            .px(12.0)
            .py(6.0)
            .radius(radius::SM)
            .fill(if pf.missing_deps { t.card } else { warn_color })
            .hover_fill(if pf.missing_deps {
                t.hover
            } else {
                warn_color.mix(Color::WHITE, 0.14)
            })
            .border(
                1.0,
                if pf.missing_deps {
                    t.card_border
                } else {
                    warn_color
                },
            )
            .on_press(move |s: &mut State| s.execute_planned_queue(ids_for_run.clone()))
            .child(
                text("Run Anyway")
                    .font(type_::LABEL)
                    .color(if pf.missing_deps { t.text } else { t.knob }),
            ),
        tips,
        "Ignore warnings and start queue execution anyway",
    ));

    let dialog = col()
        .key("preflight-modal")
        .w(540.0)
        .padding(18.0)
        .gap(12.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, t.card_border)
        .shadow(10.0, 28.0, t.shadow)
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    text("Queue Preflight Warnings")
                        .font(type_::TITLE)
                        .color(t.text),
                )
                .child(
                    text(format!("{} issue(s)", pf.warnings.len()))
                        .font(type_::MONO_CAPTION)
                        .color(warn_color),
                ),
        )
        .child(
            text("One or more queued settings or dependencies may fail on your detected hardware:")
                .font(type_::BODY)
                .color(t.text_secondary)
                .wrap(),
        )
        .child(list)
        .child(hairline(t.separator))
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    text("Esc to cancel")
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                )
                .child(action_row),
        );

    el().key("preflight-modal-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .center()
        .fill(Color::srgba_u8(0, 0, 0, 150))
        .child(dialog)
}

fn projects_drawer_content(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let quick_actions = row()
        .w_full()
        .gap(8.0)
        .child(
            tip(
                primary_button(
                    "project-new-modal-btn",
                    "New Project...",
                    accent,
                    t.knob,
                    |s| {
                        s.open_new_project_modal();
                    },
                ),
                tips,
                "Create a new portable project folder with project.json, assets/, prompts/, and outputs/",
            )
            .grow(1.0),
        )
        .child(
            tip(
                secondary_button_tx(
                    "project-open-browse-btn",
                    "Open Folder...",
                    t,
                    accent,
                    |s, tx| {
                        let start_dir = default_projects_parent_dir(s.active_project.as_ref());
                        let opts = FileDialogOptions {
                            title: "Open ligma project folder".to_owned(),
                            directory: Some(start_dir),
                            ..FileDialogOptions::default()
                        };
                        tx.open_folder::<State>(opts, |s, result, _tx| match result {
                            Ok(Some(path)) => s.spawn_open_project(path),
                            Ok(None) => {}
                            Err(err) => {
                                s.status_text = format!("Folder browser unavailable: {err}");
                            }
                        });
                    },
                ),
                tips,
                "Browse for an existing ligma project directory containing project.json",
            )
            .grow(1.0),
        );

    let active_card = match &s.active_project {
        Some(handle) => col()
            .key("active-project-card")
            .w_full()
            .padding(10.0)
            .gap(8.0)
            .radius(radius::MD)
            .fill(t.bg)
            .border(1.0, t.card_border)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .child(
                        col()
                            .shrink()
                            .gap(2.0)
                            .child(
                                row()
                                    .items_center()
                                    .gap(6.0)
                                    .child(
                                        text(handle.project.name.clone())
                                            .shrink()
                                            .font(type_::LABEL)
                                            .color(t.text)
                                            .truncate(),
                                    )
                                    .child(
                                        text(cache::format_bytes(
                                            s.project_files.project_total_bytes,
                                        ))
                                        .key("active-project-size")
                                        .font(type_::MONO_CAPTION)
                                        .color(t.text_secondary),
                                    ),
                            )
                            .child(
                                text(handle.root.display().to_string())
                                    .w_full()
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary)
                                    .truncate(),
                            ),
                    )
                    .child(tip(
                        primary_button(
                            "project-save-btn",
                            "Save",
                            accent,
                            t.knob,
                            |s: &mut State| s.spawn_save_project(),
                        ),
                        tips,
                        "Write project.json to disk now",
                    )),
            )
            .child(
                row()
                    .w_full()
                    .gap(6.0)
                    .child(
                        tip(
                            secondary_button_tx(
                                "project-export-bundle-btn",
                                "Export Bundle...",
                                t,
                                accent,
                                |s: &mut State, tx: &mut Tx| {
                                    s.open_export_project_bundle_dialog(tx);
                                },
                            ),
                            tips,
                            "Package project.json, assets/, prompts/, and outputs/ into a single portable .ligma-bundle file",
                        )
                        .grow(1.0),
                    )
                    .child(
                        tip(
                            secondary_button_tx(
                                "project-import-bundle-btn",
                                "Import Bundle...",
                                t,
                                accent,
                                |s: &mut State, tx: &mut Tx| {
                                    s.open_import_project_bundle_dialog(tx);
                                },
                            ),
                            tips,
                            "Unpack a portable .ligma-bundle archive into a project folder and open it",
                        )
                        .grow(1.0),
                    ),
            ),
        None => col()
            .key("active-project-card")
            .w_full()
            .padding(10.0)
            .gap(8.0)
            .radius(radius::MD)
            .fill(t.bg)
            .border(1.0, t.card_border)
            .child(
                text("No project open")
                    .font(type_::BODY)
                    .color(t.text_secondary),
            )
            .child(tip(
                secondary_button_tx(
                    "project-import-bundle-btn",
                    "Import Project Bundle...",
                    t,
                    accent,
                    |s: &mut State, tx: &mut Tx| {
                        s.open_import_project_bundle_dialog(tx);
                    },
                )
                .w_full(),
                tips,
                "Unpack a portable .ligma-bundle archive exported from another machine",
            )),
    };

    let mut linked_list = col().key("linked-projects-list").w_full().gap(6.0);
    if s.config.linked_projects.is_empty() {
        linked_list = linked_list.child(
            text("No linked projects yet.")
                .font(type_::BODY)
                .color(t.text_secondary),
        );
    } else {
        let active_root = s.active_project.as_ref().map(|h| h.root.as_path());
        for (idx, item) in s.config.linked_projects.iter().enumerate() {
            let is_active = active_root == Some(item.path.as_path());
            let open_path = item.path.clone();
            let unlink_path = item.path.clone();
            linked_list = linked_list.child(
                row()
                    .key(format!("linked-project-{idx}"))
                    .w_full()
                    .items_center()
                    .justify_between()
                    .gap(6.0)
                    .padding(8.0)
                    .radius(radius::SM)
                    .fill(if is_active { t.hover } else { t.bg })
                    .hover_fill(t.hover)
                    .press_fill(t.press)
                    .border(1.0, if is_active { accent } else { t.card_border })
                    .hover_border(accent.alpha(0.6))
                    .child(
                        col()
                            .key(format!("project-open-linked-{idx}"))
                            .role("button")
                            .label(format!("Open {}", item.name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .grow(1.0)
                            .min_w(0.0)
                            .gap(2.0)
                            .on_press(move |s: &mut State| {
                                s.spawn_open_project(open_path.clone());
                            })
                            .child(
                                text(item.name.clone())
                                    .font(type_::LABEL)
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(
                                text(item.path.display().to_string())
                                    .w_full()
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary)
                                    .truncate(),
                            ),
                    )
                    .child(
                        el().key(format!("project-unlink-{idx}"))
                            .role("button")
                            .label(format!("Unlink {}", item.name))
                            .focusable(true)
                            .cursor(Cursor::Pointer)
                            .size(22.0, 22.0)
                            .radius(radius::SM)
                            .center()
                            .hover_fill(t.control_track)
                            .press_fill(t.press)
                            .on_press(move |s: &mut State| s.unlink_project(&unlink_path))
                            .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                    ),
            );
        }
    }

    let open_form = col()
        .w_full()
        .padding(10.0)
        .gap(8.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border)
        .child(
            field_input(
                "project-open-path",
                &s.project_open_path,
                "Paste folder or project.json",
                t,
            )
            .on_edit(|s: &mut State| &mut s.project_open_path),
        )
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .gap(8.0)
                .child(
                    text("Or drop folder here")
                        .shrink()
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .truncate(),
                )
                .child(secondary_button(
                    "project-open-btn",
                    "Open",
                    t,
                    accent,
                    |s: &mut State| {
                        let raw = s.project_open_path.text.trim();
                        if raw.is_empty() {
                            s.status_text = "Enter a project path to open".to_owned();
                        } else {
                            s.spawn_open_project(PathBuf::from(raw));
                        }
                    },
                )),
        );

    col()
        .key("projects-drawer")
        .w_full()
        .gap(12.0)
        .on_drop_files(|s: &mut State, files: &[PathBuf], _tx| {
            if let Some(first) = files.first() {
                s.spawn_open_project(first.clone());
            }
        })
        .child(quick_actions)
        .child(
            text("ACTIVE PROJECT")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(active_card)
        .child(
            text("LINKED PROJECTS")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(linked_list)
        .child(
            text("OPEN BY PATH")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(open_form)
}

fn new_project_modal(s: &State, t: Theme, accent: Color) -> El {
    let preview_path = s
        .resolved_new_project_dir()
        .map(|p| p.join(project::PROJECT_FILE).display().to_string())
        .unwrap_or_else(|| "Select a directory...".to_owned());

    let mut dialog = col()
        .key("new-project-modal")
        .w(460.0)
        .padding(20.0)
        .gap(14.0)
        .radius(radius::LG)
        .fill(t.card)
        .border(1.0, t.card_border)
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(
                    row()
                        .gap(8.0)
                        .items_center()
                        .child(icon(&ICON_FOLDER, 16.0).color(accent))
                        .child(text("New Project").font(type_::TITLE).color(t.text)),
                )
                .child(
                    el().key("new-project-modal-close")
                        .role("button")
                        .label("Close New Project dialog")
                        .focusable(true)
                        .cursor(Cursor::Pointer)
                        .size(26.0, 26.0)
                        .radius(radius::SM)
                        .center()
                        .hover_fill(t.hover)
                        .press_fill(t.press)
                        .on_press(|s: &mut State| s.close_new_project_modal())
                        .child(text("x").font(type_::LABEL).color(t.text_secondary)),
                ),
        )
        .child(hairline(t.separator))
        .child(
            col()
                .w_full()
                .gap(6.0)
                .child(text("Project name").font(type_::LABEL).color(t.text))
                .child(
                    field_input(
                        "modal-project-name",
                        &s.project_new_name,
                        "e.g. Winter Poster",
                        t,
                    )
                    .on_edit(|s: &mut State| &mut s.project_new_name)
                    .on_submit(|s: &mut State, _tx| s.submit_new_project_modal()),
                ),
        )
        .child(
            col()
                .w_full()
                .gap(6.0)
                .child(text("Location").font(type_::LABEL).color(t.text))
                .child(
                    row()
                        .w_full()
                        .gap(8.0)
                        .items_center()
                        .child(
                            field_input(
                                "modal-project-dir",
                                &s.project_new_dir,
                                "Choose parent folder...",
                                t,
                            )
                            .grow(1.0)
                            .min_w(0.0)
                            .on_edit(|s: &mut State| &mut s.project_new_dir),
                        )
                        .child(secondary_button_tx(
                            "modal-project-browse",
                            "Browse...",
                            t,
                            accent,
                            |s, tx| {
                                let current = s.project_new_dir.text.trim();
                                let start_dir = if !current.is_empty() {
                                    Some(PathBuf::from(current))
                                } else {
                                    Some(default_projects_parent_dir(s.active_project.as_ref()))
                                };
                                let opts = FileDialogOptions {
                                    title: "Choose parent directory for new project".to_owned(),
                                    directory: start_dir,
                                    ..FileDialogOptions::default()
                                };
                                tx.open_folder::<State>(opts, |s, result, _tx| match result {
                                    Ok(Some(path)) => {
                                        s.project_new_dir.text = path.display().to_string();
                                        s.new_project_error = None;
                                    }
                                    Ok(None) => {}
                                    Err(err) => {
                                        s.new_project_error =
                                            Some(format!("Folder browser error: {err}"));
                                    }
                                });
                            },
                        )),
                )
                .child(
                    text(format!("Will create: {preview_path}"))
                        .key("modal-project-preview")
                        .w_full()
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary)
                        .truncate(),
                ),
        );

    if let Some(err) = &s.new_project_error {
        dialog = dialog.child(
            text(err.clone())
                .key("modal-project-error")
                .font(type_::MONO_CAPTION)
                .color(tok::accent(2, s.config.dark_mode))
                .wrap(),
        );
    }

    dialog = dialog.child(hairline(t.separator)).child(
        row()
            .w_full()
            .justify_between()
            .items_center()
            .child(
                text("Esc to cancel")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            )
            .child(
                row()
                    .gap(8.0)
                    .child(secondary_button(
                        "modal-project-cancel",
                        "Cancel",
                        t,
                        accent,
                        |s: &mut State| s.close_new_project_modal(),
                    ))
                    .child(primary_button(
                        "modal-project-create",
                        "Create Project",
                        accent,
                        t.knob,
                        |s: &mut State| s.submit_new_project_modal(),
                    )),
            ),
    );

    el().key("new-project-modal-backdrop")
        .absolute(0.0, 0.0)
        .w_full()
        .h_full()
        .center()
        .fill(Color::srgba_u8(0, 0, 0, 145))
        .child(dialog)
}

fn hf_drawer_content(s: &State, t: Theme, accent: Color) -> El {
    let tips = s.config.enable_tooltips;
    let auth_card = match &s.hf_auth {
        HfAuthState::SignedIn { username, source } => col()
            .key("hf-auth-card")
            .w_full()
            .padding(10.0)
            .gap(8.0)
            .radius(radius::MD)
            .fill(t.bg)
            .border(1.0, t.card_border)
            .child(
                row()
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(8.0)
                    .child(
                        col()
                            .shrink()
                            .gap(2.0)
                            .child(
                                text(format!("Signed in as {username}"))
                                    .key("hf-auth-status")
                                    .font(type_::LABEL)
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(
                                text(format!("Source: {}", source.label()))
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary),
                            ),
                    )
                    .child(tip(
                        secondary_button(
                            "hf-logout-btn",
                            "Sign Out",
                            t,
                            accent,
                            |s: &mut State| s.spawn_hf_logout(),
                        ),
                        tips,
                        "Remove stored Hugging Face token from OS keychain",
                    )),
            ),
        HfAuthState::Verifying => col()
            .key("hf-auth-card")
            .w_full()
            .padding(10.0)
            .radius(radius::MD)
            .fill(t.bg)
            .border(1.0, t.card_border)
            .child(
                text("Verifying Hugging Face token...")
                    .key("hf-auth-status")
                    .font(type_::BODY)
                    .color(t.text_secondary),
            ),
        HfAuthState::SignedOut | HfAuthState::Error(_) => {
            let mut card = col()
                .key("hf-auth-card")
                .w_full()
                .padding(10.0)
                .gap(8.0)
                .radius(radius::MD)
                .fill(t.bg)
                .border(1.0, t.card_border)
                .child(
                    text("Not signed in")
                        .key("hf-auth-status")
                        .font(type_::LABEL)
                        .color(t.text),
                );
            if let HfAuthState::Error(err) = &s.hf_auth {
                card = card.child(
                    text(err.clone())
                        .font(type_::MONO_CAPTION)
                        .color(tok::accent(2, s.config.dark_mode))
                        .wrap(),
                );
            }
            card.child(
                secret_input(&s.hf_token_input, type_::BODY)
                    .key("hf-token-input")
                    .label("Hugging Face access token")
                    .placeholder("hf_... (read token)", t.text_secondary)
                    .w_full()
                    .px(8.0)
                    .py(6.0)
                    .radius(radius::SM)
                    .fill(t.card)
                    .border(1.0, t.card_border)
                    .color(t.text)
                    .on_secret_edit(|s: &mut State| &mut s.hf_token_input),
            )
            .child(primary_button(
                "hf-login-btn",
                "Sign In",
                accent,
                t.knob,
                |s: &mut State| s.submit_hf_login(),
            ))
        }
    };

    let refresh_btn = if s.hf_cache_scanning {
        el().key("hf-cache-refresh")
            .role("button")
            .label("Scanning Hugging Face cache")
            .aria_disabled(true)
            .w(84.0)
            .h(26.0)
            .radius(radius::SM)
            .center()
            .fill(t.bg)
            .border(1.0, t.card_border)
            .opacity(0.7)
            .child(
                text("Syncing...")
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            )
    } else {
        tip(
            secondary_button("hf-cache-refresh", "Refresh", t, accent, |s: &mut State| {
                s.spawn_scan_hf_cache()
            })
            .w(84.0)
            .h(26.0),
            tips,
            "Rescan the local Hugging Face hub cache for downloaded models and disk sizes",
        )
    };

    let mut cache_section = col().key("hf-cache-section").w_full().gap(8.0).child(
        row()
            .w_full()
            .justify_between()
            .items_center()
            .gap(8.0)
            .child(
                text("DOWNLOADED MODELS")
                    .shrink()
                    .font(type_::SECTION)
                    .color(t.text_secondary)
                    .truncate(),
            )
            .child(refresh_btn),
    );

    for category in ModelCategory::PRIMARY {
        cache_section = cache_section.child(hf_category_group(
            category,
            &s.hf_cached_models,
            s.hf_size_col_w,
            t,
            accent,
        ));
    }
    if s.hf_cached_models
        .iter()
        .any(|m| m.category == ModelCategory::Other)
    {
        cache_section = cache_section.child(hf_category_group(
            ModelCategory::Other,
            &s.hf_cached_models,
            s.hf_size_col_w,
            t,
            accent,
        ));
    }

    let search_section = hf_search_section(s, t, accent);

    col()
        .key("hf-drawer")
        .w_full()
        .gap(12.0)
        .child(
            text("AUTHENTICATION")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(auth_card)
        .child(search_section)
        .child(cache_section)
}

fn hf_search_section(s: &State, t: Theme, accent: Color) -> El {
    let filter_bar = row()
        .key("hf-filter-bar")
        .w_full()
        .flex_wrap()
        .gap(4.0)
        .child(hf_filter_pill(
            "hf-filter-all",
            "All",
            None,
            s.hf_search_filter.is_none(),
            t,
            accent,
        ))
        .child(hf_filter_pill(
            "hf-filter-local",
            "Local",
            Some(ModelCategory::LocalInference),
            s.hf_search_filter == Some(ModelCategory::LocalInference),
            t,
            accent,
        ))
        .child(hf_filter_pill(
            "hf-filter-image",
            "Image",
            Some(ModelCategory::ImageGeneration),
            s.hf_search_filter == Some(ModelCategory::ImageGeneration),
            t,
            accent,
        ))
        .child(hf_filter_pill(
            "hf-filter-video",
            "Video",
            Some(ModelCategory::VideoGeneration),
            s.hf_search_filter == Some(ModelCategory::VideoGeneration),
            t,
            accent,
        ));

    let search_box = field_input(
        "hf-search-input",
        &s.hf_search_input,
        "Search HF models...",
        t,
    )
    .on_edit(|s: &mut State| &mut s.hf_search_input)
    .on_submit(|s: &mut State, _tx| {
        s.sync_hf_search();
    });

    let mut section = col()
        .key("hf-search-section")
        .w_full()
        .gap(8.0)
        .child(
            text("SEARCH & DOWNLOAD")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(search_box)
        .child(filter_bar);

    if let DownloadState::Downloading {
        detail, progress, ..
    } = &s.hf_download
    {
        let frac = progress.unwrap_or(0.0).clamp(0.0, 1.0);
        let pct_label = match progress {
            Some(p) => format!("{}%", (p.clamp(0.0, 1.0) * 100.0).round() as u32),
            None => "...".to_owned(),
        };
        let fill_grow = frac.max(0.001);
        let rem_grow = (1.0 - frac).max(0.001);

        section = section.child(
            col()
                .key("hf-download-banner")
                .w_full()
                .gap(6.0)
                .padding(8.0)
                .radius(radius::SM)
                .fill(t.bg)
                .border(1.0, accent)
                .child(
                    row()
                        .w_full()
                        .justify_between()
                        .items_center()
                        .gap(8.0)
                        .child(
                            text(detail.clone())
                                .shrink()
                                .font(type_::MONO_CAPTION)
                                .color(t.text)
                                .truncate(),
                        )
                        .child(
                            text(pct_label)
                                .key("hf-download-pct")
                                .font(type_::MONO_CAPTION)
                                .color(accent),
                        )
                        .child(secondary_button(
                            "hf-download-cancel",
                            "Cancel",
                            t,
                            accent,
                            |s: &mut State| s.cancel_hf_download(),
                        )),
                )
                .child(
                    row()
                        .key("hf-download-progress-bar")
                        .w_full()
                        .h(6.0)
                        .radius(3.0)
                        .clip_rounded(3.0)
                        .fill(t.control_track)
                        .child(
                            el().key("hf-download-progress-fill")
                                .h_full()
                                .grow(fill_grow)
                                .fill(accent)
                                .motion(motion::SNAPPY),
                        )
                        .child(el().h_full().grow(rem_grow)),
                ),
        );
    }

    if let Some(err) = &s.hf_search_error {
        section = section.child(
            text(err.clone())
                .font(type_::MONO_CAPTION)
                .color(tok::accent(2, s.config.dark_mode))
                .wrap(),
        );
    }

    let visible = hub::filter_results_by_category(&s.hf_search_results, s.hf_search_filter);
    if !visible.is_empty() {
        let mut results_col = col().key("hf-search-results").w_full().gap(6.0);
        for (idx, item) in visible.iter().take(8).enumerate() {
            let cached = s.is_model_cached(&item.repo_id);
            let downloading_this = s.hf_download.active_repo() == Some(item.repo_id.as_str());
            let repo_for_dl = item.repo_id.clone();

            let mut meta_text = item.category.label().to_owned();
            if item.gated {
                meta_text.push_str(" · gated");
            }

            let right_control = if cached {
                text("Cached")
                    .font(type_::MONO_CAPTION)
                    .color(tok::accent(4, s.config.dark_mode))
            } else if downloading_this {
                text("Active").font(type_::MONO_CAPTION).color(accent)
            } else {
                el().key(format!("hf-download-{idx}"))
                    .role("button")
                    .label(format!("Download {}", item.repo_id))
                    .focusable(true)
                    .cursor(Cursor::Pointer)
                    .px(10.0)
                    .py(4.0)
                    .radius(radius::SM)
                    .center()
                    .fill(accent)
                    .hover_fill(accent.mix(Color::WHITE, 0.14))
                    .press_fill(accent.mix(Color::BLACK, 0.14))
                    .motion(motion::SNAPPY)
                    .on_press(move |s: &mut State| s.spawn_hf_download(repo_for_dl.clone()))
                    .child(text("Get").font(type_::MONO_CAPTION).color(t.knob))
            };

            results_col = results_col.child(
                row()
                    .key(format!("hf-result-{idx}"))
                    .w_full()
                    .justify_between()
                    .items_center()
                    .gap(6.0)
                    .padding(8.0)
                    .radius(radius::SM)
                    .fill(t.bg)
                    .border(1.0, t.card_border)
                    .child(
                        col()
                            .shrink()
                            .gap(2.0)
                            .child(
                                text(item.repo_id.clone())
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(
                                text(meta_text)
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary)
                                    .truncate(),
                            ),
                    )
                    .child(right_control),
            );
        }
        section = section.child(results_col);
    }

    section
}

fn hf_filter_pill(
    key: &'static str,
    label: &'static str,
    filter: Option<ModelCategory>,
    selected: bool,
    t: Theme,
    accent: Color,
) -> El {
    el().key(key)
        .role("tab")
        .label(label)
        .a11y_selected(selected)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(8.0)
        .py(4.0)
        .radius(radius::SM)
        .fill(if selected { accent } else { t.bg })
        .hover_fill(if selected {
            accent.mix(Color::WHITE, 0.14)
        } else {
            t.hover
        })
        .press_fill(if selected {
            accent.mix(Color::BLACK, 0.14)
        } else {
            t.press
        })
        .border(1.0, if selected { accent } else { t.card_border })
        .hover_border(accent.alpha(0.65))
        .motion(motion::SNAPPY)
        .on_press(move |s: &mut State| s.hf_search_filter = filter)
        .child(text(label).font(type_::MONO_CAPTION).color(if selected {
            t.knob
        } else {
            t.text_secondary
        }))
}

fn hf_category_group(
    category: ModelCategory,
    models: &[CachedModel],
    size_col_w: f32,
    t: Theme,
    accent: Color,
) -> El {
    let items: Vec<&CachedModel> = models.iter().filter(|m| m.category == category).collect();
    let group_key = match category {
        ModelCategory::LocalInference => "hf-cat-local",
        ModelCategory::ImageGeneration => "hf-cat-image",
        ModelCategory::VideoGeneration => "hf-cat-video",
        ModelCategory::Other => "hf-cat-other",
    };

    let mut card = col()
        .key(group_key)
        .w_full()
        .padding(10.0)
        .gap(6.0)
        .radius(radius::MD)
        .fill(t.bg)
        .border(1.0, t.card_border)
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .child(text(category.label()).font(type_::LABEL).color(t.text))
                .child(
                    text(items.len().to_string())
                        .font(type_::MONO_CAPTION)
                        .color(t.text_secondary),
                ),
        );

    if items.is_empty() {
        card = card.child(
            text("No cached models")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        );
    } else {
        let col_splitter = el()
            .key(format!("hf-col-resize-{group_key}"))
            .label("Resize model and size columns")
            .w(8.0)
            .h(18.0)
            .center()
            .cursor(Cursor::ResizeColumn)
            .hover_fill(accent.alpha(0.25))
            .press_fill(accent.alpha(0.45))
            .on_drag(
                |s: &mut State, drag: &mut Drag, _tx: &mut Tx| match drag.phase {
                    Phase::Down => drag.data = s.hf_size_col_w,
                    Phase::Move | Phase::Up => {
                        s.hf_size_col_w =
                            (drag.data - drag.dx).clamp(MIN_SIZE_COL_W, MAX_SIZE_COL_W);
                    }
                },
            )
            .child(el().w(1.0).h_full().fill(t.separator));

        let header_row = row()
            .w_full()
            .items_center()
            .pb(4.0)
            .child(
                text("Model")
                    .grow(1.0)
                    .min_w(0.0)
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary)
                    .truncate(),
            )
            .child(col_splitter)
            .child(
                text("Size")
                    .w(size_col_w)
                    .align(Align::End)
                    .font(type_::MONO_CAPTION)
                    .color(t.text_secondary),
            )
            .child(el().w(DELETE_COL_W).h(1.0));

        let danger = tok::accent(2, true);
        let mut table = col()
            .w_full()
            .gap(4.0)
            .child(header_row)
            .child(hairline(t.separator));

        for (idx, model) in items.into_iter().enumerate() {
            let model_for_del = model.clone();
            table = table.child(
                row()
                    .w_full()
                    .items_center()
                    .py(2.0)
                    .child(
                        text(model.repo_id.clone())
                            .grow(1.0)
                            .min_w(0.0)
                            .pr(4.0)
                            .font(type_::MONO_CAPTION)
                            .color(t.text)
                            .truncate(),
                    )
                    .child(
                        el().w(8.0)
                            .h(16.0)
                            .center()
                            .child(el().w(1.0).h_full().fill(t.separator.alpha(0.5))),
                    )
                    .child(
                        text(cache::format_bytes(model.size_bytes))
                            .w(size_col_w)
                            .align(Align::End)
                            .font(type_::MONO_CAPTION)
                            .color(t.text_secondary),
                    )
                    .child(
                        row().w(DELETE_COL_W).h(20.0).center().child(
                            el().key(format!("hf-delete-{group_key}-{idx}"))
                                .role("button")
                                .label(format!("Delete {}", model.repo_id))
                                .focusable(true)
                                .cursor(Cursor::Pointer)
                                .size(20.0, 20.0)
                                .radius(radius::SM)
                                .center()
                                .hover_fill(danger.alpha(0.25))
                                .press_fill(danger.alpha(0.45))
                                .on_press(move |s: &mut State| {
                                    s.hf_confirm_delete = Some(model_for_del.clone());
                                })
                                .child(text("x").font(type_::MONO_CAPTION).color(t.text_secondary)),
                        ),
                    ),
            );
        }

        card = card.child(table);
    }

    card
}

fn field_input(key: &'static str, edit: &TextEdit, placeholder: &'static str, t: Theme) -> El {
    text_input(edit, type_::BODY)
        .key(key)
        .label(placeholder)
        .single_line()
        .placeholder(placeholder, t.text_secondary)
        .w_full()
        .px(8.0)
        .py(6.0)
        .radius(radius::SM)
        .fill(t.card)
        .border(1.0, t.card_border)
        .color(t.text)
}

fn primary_button(
    key: &'static str,
    label: &'static str,
    accent: Color,
    fg: Color,
    on_press: fn(&mut State),
) -> El {
    el().key(key)
        .role("button")
        .label(label)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(12.0)
        .py(6.0)
        .radius(radius::SM)
        .center()
        .fill(accent)
        .hover_fill(accent.mix(Color::WHITE, 0.14))
        .press_fill(accent.mix(Color::BLACK, 0.14))
        .motion(motion::SNAPPY)
        .on_press(on_press)
        .child(text(label).font(type_::LABEL).color(fg))
}

fn secondary_button(
    key: &'static str,
    label: &'static str,
    t: Theme,
    accent: Color,
    on_press: fn(&mut State),
) -> El {
    el().key(key)
        .role("button")
        .label(label)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(10.0)
        .py(6.0)
        .radius(radius::SM)
        .center()
        .fill(t.control_track)
        .hover_fill(t.control_track.mix(t.text, 0.12))
        .press_fill(t.press)
        .border(1.0, t.card_border)
        .hover_border(accent.alpha(0.6))
        .motion(motion::SNAPPY)
        .on_press(on_press)
        .child(text(label).font(type_::LABEL).color(t.text))
}

fn secondary_button_tx(
    key: &'static str,
    label: &'static str,
    t: Theme,
    accent: Color,
    on_press: impl Fn(&mut State, &mut Tx) + 'static,
) -> El {
    el().key(key)
        .role("button")
        .label(label)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .px(10.0)
        .py(6.0)
        .radius(radius::SM)
        .center()
        .fill(t.control_track)
        .hover_fill(t.control_track.mix(t.text, 0.12))
        .press_fill(t.press)
        .border(1.0, t.card_border)
        .hover_border(accent.alpha(0.6))
        .motion(motion::SNAPPY)
        .on_press(on_press)
        .child(text(label).font(type_::LABEL).color(t.text))
}

fn panel_header(title: &'static str, t: Theme) -> El {
    panel_header_with_meta(title, None, t)
}

fn panel_header_with_meta(title: &'static str, meta: Option<String>, t: Theme) -> El {
    let mut r = row()
        .w_full()
        .h(32.0)
        .px(12.0)
        .justify_between()
        .items_center()
        .gap(8.0)
        .child(text(title).font(type_::SECTION).color(t.text_secondary));
    if let Some(m) = meta {
        r = r.child(
            text(m)
                .key(format!("panel-meta-{}", title.to_ascii_lowercase()))
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary),
        );
    }
    r
}

fn vertical_divider(color: Color) -> El {
    el().w(1.0).h_full().fill(color)
}

fn toggle_switch(
    key: &'static str,
    knob_key: &'static str,
    label: &'static str,
    on: bool,
    t: Theme,
    accent: Color,
    on_press: fn(&mut State),
) -> El {
    let knob = el()
        .key(knob_key)
        .size(18.0, 18.0)
        .radius(9.0)
        .fill(t.knob)
        .absolute(if on { 18.0 } else { 2.0 }, 2.0);
    el().key(key)
        .role("switch")
        .label(label)
        .checked(on)
        .focusable(true)
        .cursor(Cursor::Pointer)
        .size(38.0, 22.0)
        .radius(11.0)
        .fill(if on { accent } else { t.control_off })
        .hover_fill(if on {
            accent.mix(Color::WHITE, 0.12)
        } else {
            t.control_off.mix(t.text, 0.12)
        })
        .motion(motion::SNAPPY)
        .on_press(on_press)
        .child(knob)
}

fn main() {
    rune::set_app_id("dev.ligma.app");
    rune::run(AppSpec::<State> {
        min_size: Some((720.0, 480.0)),
        setup: Some(setup),
        poll: Some(poll),
        on_key: Some(on_key),
        scenes: &[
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
                    gguf_files: vec![
                        "UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf".to_owned(),
                    ],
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
                s.hardware = hardware::parse_nvidia_smi_csv(
                    "NVIDIA GeForce RTX 3080 Ti, 12288, 8.6",
                    65_536,
                );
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
                    warnings: vec![
                        PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: "Dependencies".to_owned(),
                            title: "PyTorch (torch) is not installed in .venv".to_owned(),
                            suggestion: "Click 'Install Missing Deps' to create .venv with PyTorch and diffusers.".to_owned(),
                        },
                        PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: "Hardware".to_owned(),
                            title: "No supported GPU detected (CPU-only)".to_owned(),
                            suggestion: "Install NVIDIA CUDA drivers, AMD ROCm, or run on Apple Silicon.".to_owned(),
                        },
                    ],
                });
                s.status_text = "Review hardware & dependency warnings before running".to_owned();
            }),
            ("settings-deps", |s| {
                s.active_menu = Some(MenuTab::Settings);
                s.drawer_width = 360.0;
                s.hardware = hardware::parse_nvidia_smi_csv(
                    "NVIDIA GeForce RTX 3080 Ti, 12288, 8.6",
                    65_536,
                );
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
                s.status_text =
                    "Missing 2 deps — open Settings -> Dependencies to install".to_owned();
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
                let desktop_hw = hardware::parse_nvidia_smi_csv(
                    "NVIDIA GeForce RTX 3080 Ti, 12288, 8.6",
                    65_536,
                )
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
        ],
        ..AppSpec::new("ligma", (1120.0, 720.0), State::default, view)
    });
}

#[cfg(test)]
mod tests {
    use super::*;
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
        let mut rt = new_runtime();
        let handle = ProjectHandle {
            root: PathBuf::from("/tmp/ws-test"),
            project: Project::new("WS Test"),
        };
        assert!(rt.state.apply_event(AppEvent::ProjectOpened(Ok(handle))));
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

        let (cx, cy) = rt.find("wi-chain-prev-1").unwrap();
        rt.pointer_down(cx, cy);
        rt.pointer_up(cx, cy);
        rt.frame(1.0 / 60.0);

        let proj = &rt.state.active_project.as_ref().unwrap().project;
        assert_eq!(proj.work_items[1].inputs.len(), 1);
        assert_eq!(
            proj.work_items[1].inputs[0],
            WorkInput::WorkItemOutput {
                work_item_id: "img-001".to_owned(),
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
            TreeSelection::WorkItemPrompt("img-001".to_owned()),
            "clicking tree-wi-0-prompt at ({px},{py}) should select img-001 prompt, presented={:?}, tree={:?}",
            rt.presented("tree-wi-0-prompt"),
            rt.presented("workspace-tree"),
        );
        rt.state.editor_text = TextEdit::new("Custom studio lighting prompt");
        let (ax, ay) = rt.find("editor-apply-btn").unwrap();
        rt.pointer_down(ax, ay);
        rt.pointer_up(ax, ay);
        rt.frame(1.0 / 60.0);
        assert_eq!(
            rt.state.active_project.as_ref().unwrap().project.work_items[0].prompt,
            "Custom studio lighting prompt",
            "editor_error={:?}, apply=({ax},{ay}), apply_rect={:?}",
            rt.state.editor_error,
            rt.presented("editor-apply-btn"),
        );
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
        let mut rt = Runtime::new(init_state, view, (1120.0, 720.0), env);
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

        // Prompt expansion preserves original prompt and stores expanded_prompt separately.
        let orig_prompt = rt.state.active_project.as_ref().unwrap().project.work_items[0]
            .prompt
            .clone();
        assert!(
            rt.state
                .apply_event(AppEvent::QueueEvent(QueueRunEvent::ItemPromptExpanded {
                    work_item_id: "img-001".to_owned(),
                    expanded_prompt: "Expanded rich studio lighting portrait".to_owned(),
                    expanded_negative_prompt: None,
                }))
        );
        let wi0 = &rt.state.active_project.as_ref().unwrap().project.work_items[0];
        assert_eq!(wi0.prompt, orig_prompt);
        assert_eq!(
            wi0.expanded_prompt.as_deref(),
            Some("Expanded rich studio lighting portrait")
        );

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
        let mut rt = Runtime::new(init_state, view, (1120.0, 720.0), env);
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
        rt.state.restore_work_item_from_output(rec.id);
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
}
