//! ligma — Local Image Generation and Media Application.
//! Native GPU-rendered Rust UI built with Rune.
//!
//! Run:      `cargo run`
//! Headless: `cargo run -- --snap target/ligma.png`

#![forbid(unsafe_code)]

mod config;
mod hf;
mod icons;
mod project;

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{self, Receiver, Sender};
use std::time::Duration;

use rune::tok::{self, Theme, motion, radius, type_};
use rune::{
    Align, AppSpec, Color, Cursor, Cx, Drag, El, FileDialogOptions, Icon, Key, KeyEvent, Latest,
    Phase, ScrollSpec, SecretInput, TextEdit, Tx, Waker, col, el, hairline, icon, row,
    secret_input, text, text_input,
};

use crate::config::AppConfig;
use crate::hf::auth::{self, HfAuthState, TokenSource};
use crate::hf::cache::{self, CachedModel, ModelCategory};
use crate::hf::hub::{self, DownloadEvent, DownloadState, HubModelResult};
use crate::icons::{ICON_APP_L, ICON_FOLDER, ICON_SETTINGS};
use crate::project::{Project, ProjectHandle};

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
}

impl MenuTab {
    const ALL: [MenuTab; 3] = [MenuTab::Settings, MenuTab::Projects, MenuTab::HuggingFace];

    fn key(self) -> &'static str {
        match self {
            MenuTab::Settings => "menu-settings",
            MenuTab::Projects => "menu-projects",
            MenuTab::HuggingFace => "menu-hf",
        }
    }

    fn label(self) -> &'static str {
        match self {
            MenuTab::Settings => "Settings",
            MenuTab::Projects => "Projects",
            MenuTab::HuggingFace => "Hugging Face",
        }
    }

    fn icon(self) -> Option<&'static Icon> {
        match self {
            MenuTab::Settings => Some(&ICON_SETTINGS),
            MenuTab::Projects => Some(&ICON_FOLDER),
            MenuTab::HuggingFace => None,
        }
    }
}

enum AppEvent {
    ConfigLoaded(Result<AppConfig, String>),
    ConfigSaved(Result<(), String>),
    ProjectOpened(Result<ProjectHandle, String>),
    ProjectCreated(Result<ProjectHandle, String>),
    ProjectSaved(Result<String, String>),
    HfAuthUpdated(HfAuthState),
    HfSignedOut(Result<(), String>),
    HfCacheScanned(Result<Vec<CachedModel>, String>),
    HfModelDeleted(Result<String, String>),
    HfDownload(DownloadEvent),
}

type SearchReply = Result<(String, Vec<HubModelResult>), String>;

struct State {
    active_project: Option<ProjectHandle>,
    status_text: String,
    active_menu: Option<MenuTab>,
    drawer_width: f32,
    workspace_split_frac: f32,
    main_split_w: f32,
    hf_size_col_w: f32,
    config: AppConfig,
    config_path: PathBuf,
    new_project_modal_open: bool,
    new_project_error: Option<String>,
    project_new_name: TextEdit,
    project_new_dir: TextEdit,
    project_open_path: TextEdit,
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
        Self {
            active_project: None,
            status_text: "Ready".to_owned(),
            active_menu: None,
            drawer_width: DEFAULT_DRAWER_W,
            workspace_split_frac: 0.5,
            main_split_w: 800.0,
            hf_size_col_w: DEFAULT_SIZE_COL_W,
            config: AppConfig::default(),
            config_path: config::default_config_path(),
            new_project_modal_open: false,
            new_project_error: None,
            project_new_name: TextEdit::default(),
            project_new_dir: TextEdit::default(),
            project_open_path: TextEdit::default(),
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
            }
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

    fn spawn_save_project(&mut self) {
        let Some(handle) = self.active_project.clone() else {
            self.status_text = "No active project to save".to_owned();
            return;
        };
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let name = handle.project.name.clone();
        self.status_text = format!("Saving project '{name}'...");
        let _ = rune::task::spawn("project-save", move || {
            let res = handle
                .project
                .save(&handle.root)
                .map(|()| name)
                .map_err(|e| e.to_string());
            let _ = tx.send(AppEvent::ProjectSaved(res));
            waker();
        });
    }

    fn activate_project(&mut self, handle: ProjectHandle, action: &str) {
        let name = handle.project.name.clone();
        let root = handle.root.clone();
        self.config.link_project(name.clone(), root.clone());
        self.config.last_project_path = Some(root);
        self.active_project = Some(handle);
        self.status_text = format!("{action} project: {name}");
        self.spawn_save_config();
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
                self.config = cfg;
                self.status_text = "Ready".to_owned();
                if let Some(path) = last_path
                    && !rune::is_headless()
                {
                    self.spawn_open_project(path);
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
            AppEvent::ProjectSaved(Ok(name)) => {
                self.status_text = format!("Saved project: {name}");
                true
            }
            AppEvent::ProjectSaved(Err(err)) => {
                self.status_text = format!("Save project failed: {err}");
                true
            }
            AppEvent::HfAuthUpdated(next) => {
                match &next {
                    HfAuthState::SignedIn { username, .. } => {
                        self.status_text = format!("Hugging Face: signed in as {username}");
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
        }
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
    s.hf_search_latest = Some(Latest::new(waker.clone()).debounce(Duration::from_millis(250)));
    s.waker = Some(waker);
    if !rune::is_headless() {
        icons::install_app_icon();
        s.spawn_load_config();
        s.spawn_check_hf_auth();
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
    if ev.key == Key::Escape {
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

fn view(s: &State, _: &mut Cx<State>) -> El {
    let dark = s.config.dark_mode;
    let t = tok::theme(dark);
    let accent = tok::accent(0, dark);

    let title_bar = row()
        .key("title-bar")
        .w_full()
        .h(TITLE_BAR_H)
        .px(12.0)
        .gap(8.0)
        .center()
        .fill(t.card)
        .child(icon(&ICON_APP_L, 20.0).key("app-logo-icon"))
        .child(
            text(s.title_text())
                .key("title-bar-text")
                .font(type_::TITLE)
                .color(t.text)
                .truncate(),
        );

    let mut menu_bar = col()
        .key("menu-bar")
        .role("tablist")
        .w(MENU_RAIL_W)
        .h_full()
        .py(8.0)
        .gap(6.0)
        .items_center()
        .fill(t.card);

    for tab in MenuTab::ALL {
        menu_bar = menu_bar.child(menu_rail_button(tab, s.active_menu == Some(tab), t, accent));
    }

    let workspace_panel = col()
        .key("workspace-panel")
        .grow(s.workspace_split_frac)
        .h_full()
        .min_w(160.0)
        .min_h(0.0)
        .fill(t.bg)
        .child(panel_header("Workspace", t))
        .child(hairline(t.separator))
        .child(
            col()
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .padding(20.0)
                .gap(6.0)
                .child(
                    text("Editing workspace")
                        .font(type_::LABEL)
                        .color(t.text_secondary),
                )
                .child(
                    text("Prompts, references, and generation controls will appear here.")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );

    let preview_panel = col()
        .key("preview-panel")
        .grow(1.0 - s.workspace_split_frac)
        .h_full()
        .min_w(160.0)
        .min_h(0.0)
        .fill(t.bg)
        .child(panel_header("Preview", t))
        .child(hairline(t.separator))
        .child(
            col()
                .grow(1.0)
                .w_full()
                .min_h(0.0)
                .padding(20.0)
                .center()
                .gap(6.0)
                .child(
                    text("Output preview")
                        .font(type_::LABEL)
                        .color(t.text_secondary),
                )
                .child(
                    text("Generated images and videos will render here.")
                        .font(type_::BODY)
                        .color(t.text_secondary)
                        .wrap(),
                ),
        );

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
        .items_center()
        .fill(t.card)
        .child(
            text(s.status_text.clone())
                .key("status-bar-text")
                .font(type_::MONO_CAPTION)
                .color(t.text_secondary)
                .truncate(),
        );

    let mut root = col()
        .w_full()
        .h_full()
        .min_h(0.0)
        .fill(t.bg)
        .child(title_bar)
        .child(hairline(t.separator))
        .child(body)
        .child(hairline(t.separator))
        .child(status_bar);

    if s.new_project_modal_open {
        root = root.child(new_project_modal(s, t, accent));
    } else if let Some(model) = &s.hf_confirm_delete {
        root = root.child(hf_delete_confirm_modal(
            model,
            s.config.dark_mode,
            t,
            accent,
        ));
    }

    root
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

fn menu_rail_button(tab: MenuTab, active: bool, t: Theme, accent: Color) -> El {
    let icon_color = if active { accent } else { t.text_secondary };
    let glyph = match tab.icon() {
        Some(ic) => icon(ic, 18.0).color(icon_color),
        None => text("HF").font(type_::SECTION).color(icon_color),
    };
    let mut btn = el()
        .key(tab.key())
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
        .child(glyph);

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
    let cfg_path_str = s.config_path.display().to_string();
    let linked_count = format!("{} linked", s.config.linked_projects.len());

    col()
        .key("settings-drawer")
        .w_full()
        .gap(12.0)
        .child(
            text("APPEARANCE")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
        .child(
            row()
                .w_full()
                .justify_between()
                .items_center()
                .gap(10.0)
                .padding(10.0)
                .radius(radius::MD)
                .fill(t.bg)
                .border(1.0, t.card_border)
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
                        s.status_text = if s.config.dark_mode {
                            "Theme: Dark".to_owned()
                        } else {
                            "Theme: Light".to_owned()
                        };
                        s.spawn_save_config();
                    },
                )),
        )
        .child(
            text("APPLICATION CONFIG")
                .font(type_::SECTION)
                .color(t.text_secondary),
        )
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
}

fn projects_drawer_content(s: &State, t: Theme, accent: Color) -> El {
    let quick_actions = row()
        .w_full()
        .gap(8.0)
        .child(
            primary_button(
                "project-new-modal-btn",
                "New Project...",
                accent,
                t.knob,
                |s| {
                    s.open_new_project_modal();
                },
            )
            .grow(1.0),
        )
        .child(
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
                                text(handle.project.name.clone())
                                    .font(type_::LABEL)
                                    .color(t.text)
                                    .truncate(),
                            )
                            .child(
                                text(handle.root.display().to_string())
                                    .w_full()
                                    .font(type_::MONO_CAPTION)
                                    .color(t.text_secondary)
                                    .truncate(),
                            ),
                    )
                    .child(primary_button(
                        "project-save-btn",
                        "Save",
                        accent,
                        t.knob,
                        |s: &mut State| s.spawn_save_project(),
                    )),
            ),
        None => col()
            .key("active-project-card")
            .w_full()
            .padding(10.0)
            .radius(radius::MD)
            .fill(t.bg)
            .border(1.0, t.card_border)
            .child(
                text("No project open")
                    .font(type_::BODY)
                    .color(t.text_secondary),
            ),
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
                    .child(secondary_button(
                        "hf-logout-btn",
                        "Sign Out",
                        t,
                        accent,
                        |s: &mut State| s.spawn_hf_logout(),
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
        secondary_button("hf-cache-refresh", "Refresh", t, accent, |s: &mut State| {
            s.spawn_scan_hf_cache()
        })
        .w(84.0)
        .h(26.0)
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
    on_press: fn(&mut State, &mut Tx),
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
    row()
        .w_full()
        .h(32.0)
        .px(12.0)
        .items_center()
        .child(text(title).font(type_::SECTION).color(t.text_secondary))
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
                s.project_new_dir.text = "/home/patrick/Projects".to_owned();
            }),
            ("hf", |s| {
                s.active_menu = Some(MenuTab::HuggingFace);
                s.hf_auth = HfAuthState::SignedIn {
                    username: "patrick".to_owned(),
                    source: TokenSource::CachedFile,
                };
                s.hf_cache_loaded = true;
                s.hf_cached_models = vec![
                    CachedModel {
                        repo_id: "Qwen/Qwen3-8B-GGUF".to_owned(),
                        category: ModelCategory::LocalInference,
                        size_bytes: 5_368_709_120,
                        snapshot_count: 1,
                        path: PathBuf::from("/cache/qwen3"),
                    },
                    CachedModel {
                        repo_id: "black-forest-labs/FLUX.2-klein-9b-kv".to_owned(),
                        category: ModelCategory::ImageGeneration,
                        size_bytes: 29_527_900_160,
                        snapshot_count: 1,
                        path: PathBuf::from("/cache/flux2"),
                    },
                    CachedModel {
                        repo_id: "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned(),
                        category: ModelCategory::VideoGeneration,
                        size_bytes: 14_495_514_624,
                        snapshot_count: 1,
                        path: PathBuf::from("/cache/wan22"),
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
                    size_bytes: 29_527_900_160,
                    snapshot_count: 1,
                    path: PathBuf::from("/cache/flux2"),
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
                s.active_menu = Some(MenuTab::Settings);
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
        rt.frame(1.0 / 60.0);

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
                    username: "patrick".to_owned(),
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
}
