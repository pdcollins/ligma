use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Duration, Instant};

use rune::{FileDialogOptions, TextEdit, Tx};

use crate::bundle;
use crate::config::{self, AppConfig, RememberedServer};
use crate::deps::{self, DependencyReport};
use crate::hardware::{self, HardwareProfile};
use crate::hf::cache::CachedModel;
use crate::hf::{auth, hub};
use crate::network::{self, DiscoveredServer, DiscoveryBeacon, LanServerHandle, ServerInfo};
use crate::project::{Project, ProjectHandle};
use crate::{
    AppEvent, MenuTab, RemoteMonitorTargets, RemoteServerState, State, default_projects_parent_dir,
    slugify_folder_name,
};

#[derive(Clone, Debug)]
pub(crate) struct RemoteMonitorConfig {
    pub(crate) initial_delay: Duration,
    pub(crate) offline_selected_interval: Duration,
    pub(crate) offline_other_interval: Duration,
    pub(crate) connected_interval: Duration,
    pub(crate) connect_timeout: Duration,
    pub(crate) total_timeout: Duration,
    pub(crate) beacon_after_failures: u32,
    pub(crate) beacon_listen_window: Duration,
    pub(crate) beacon_cooldown: Duration,
}

impl Default for RemoteMonitorConfig {
    fn default() -> Self {
        Self {
            initial_delay: Duration::from_secs(2),
            offline_selected_interval: Duration::from_secs(2),
            offline_other_interval: Duration::from_secs(5),
            connected_interval: Duration::from_secs(15),
            connect_timeout: Duration::from_secs(2),
            total_timeout: Duration::from_secs(5),
            beacon_after_failures: 3,
            beacon_listen_window: Duration::from_millis(400),
            beacon_cooldown: Duration::from_secs(15),
        }
    }
}

enum MonitorMsg {
    Probe {
        server_id: String,
        host: String,
        port: u16,
        auth_token: Option<String>,
        result: Result<Box<ServerInfo>, String>,
    },
    Beacons(HashMap<String, (String, DiscoveryBeacon)>),
}

struct ServerMonitorTrack {
    next_probe_at: Instant,
    last_connected: Option<bool>,
    last_info: Option<ServerInfo>,
    consecutive_failures: u32,
    in_flight: bool,
    last_host: String,
    last_port: u16,
    beacon_candidate: Option<(String, u16)>,
}

fn notify_monitor_signal(signal: &(Mutex<u64>, Condvar)) {
    let (lock, cvar) = signal;
    if let Ok(mut seq) = lock.lock() {
        *seq = seq.wrapping_add(1);
        cvar.notify_all();
    }
}

pub(crate) fn run_remote_server_monitor_loop<W>(
    targets: Arc<RwLock<RemoteMonitorTargets>>,
    signal: Arc<(Mutex<u64>, Condvar)>,
    stop: Arc<AtomicBool>,
    tx: Sender<AppEvent>,
    waker: W,
    cfg: RemoteMonitorConfig,
) where
    W: Fn() + Send + 'static,
{
    let (msg_tx, msg_rx) = mpsc::channel::<MonitorMsg>();
    let mut tracks: HashMap<String, ServerMonitorTrack> = HashMap::new();
    let mut prev_selected_id: Option<String> = None;
    let mut beacon_in_flight = false;
    let mut last_beacon_at: Option<Instant> = None;
    let mut seen_seq: u64 = 0;

    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }

        let snapshot = targets.read().map(|g| g.clone()).unwrap_or_default();
        let now = Instant::now();

        // 1. Drain completed probe and UDP beacon results.
        let mut channel_closed = false;
        while let Ok(msg) = msg_rx.try_recv() {
            match msg {
                MonitorMsg::Probe {
                    server_id,
                    host,
                    port,
                    auth_token,
                    result,
                } => {
                    let is_selected =
                        snapshot.selected_server_id.as_deref() == Some(server_id.as_str());
                    if let Some(track) = tracks.get_mut(&server_id) {
                        track.in_flight = false;
                        match result {
                            Ok(info_box) => {
                                let info = *info_box;
                                let changed = track.last_connected != Some(true)
                                    || track.last_info.as_ref() != Some(&info)
                                    || track.last_host != host
                                    || track.last_port != port;
                                track.last_connected = Some(true);
                                track.last_info = Some(info.clone());
                                track.consecutive_failures = 0;
                                track.last_host = host.clone();
                                track.last_port = port;
                                track.beacon_candidate = None;
                                track.next_probe_at = Instant::now() + cfg.connected_interval;
                                if changed {
                                    if tx
                                        .send(AppEvent::RemoteServerProbed {
                                            remembered_id: Some(server_id),
                                            host,
                                            port,
                                            auth_token,
                                            save_remembered: true,
                                            silent: true,
                                            result: Ok(info),
                                        })
                                        .is_err()
                                    {
                                        channel_closed = true;
                                        break;
                                    }
                                    waker();
                                }
                            }
                            Err(err) => {
                                let transitioned_offline = track.last_connected == Some(true);
                                let first_failure = track.last_connected.is_none();
                                track.last_connected = Some(false);
                                track.last_info = None;
                                track.consecutive_failures =
                                    track.consecutive_failures.saturating_add(1);
                                let interval = if is_selected {
                                    cfg.offline_selected_interval
                                } else {
                                    cfg.offline_other_interval
                                };
                                track.next_probe_at = Instant::now() + interval;
                                if transitioned_offline || first_failure {
                                    if tx
                                        .send(AppEvent::RemoteServerProbed {
                                            remembered_id: Some(server_id),
                                            host,
                                            port,
                                            auth_token,
                                            save_remembered: false,
                                            silent: true,
                                            result: Err(err),
                                        })
                                        .is_err()
                                    {
                                        channel_closed = true;
                                        break;
                                    }
                                    waker();
                                }
                            }
                        }
                    }
                }
                MonitorMsg::Beacons(beacons) => {
                    beacon_in_flight = false;
                    last_beacon_at = Some(Instant::now());
                    for srv in &snapshot.remembered_servers {
                        if let Some((b_host, beacon)) = beacons.get(&srv.id)
                            && let Some(track) = tracks.get_mut(&srv.id)
                            && track.last_connected != Some(true)
                            && (*b_host != srv.host || beacon.port != srv.port)
                        {
                            track.beacon_candidate = Some((b_host.clone(), beacon.port));
                            if !track.in_flight {
                                track.next_probe_at = Instant::now();
                            }
                        }
                    }
                }
            }
        }
        if channel_closed || stop.load(Ordering::Relaxed) {
            break;
        }

        // 2. Reconcile tracked servers with current RememberedServer list.
        let active_ids: HashSet<&str> = snapshot
            .remembered_servers
            .iter()
            .map(|s| s.id.as_str())
            .collect();
        tracks.retain(|id, _| active_ids.contains(id.as_str()));

        let selection_changed = snapshot.selected_server_id != prev_selected_id;
        for srv in &snapshot.remembered_servers {
            let entry = tracks
                .entry(srv.id.clone())
                .or_insert_with(|| ServerMonitorTrack {
                    next_probe_at: now + cfg.initial_delay,
                    last_connected: None,
                    last_info: None,
                    consecutive_failures: 0,
                    in_flight: false,
                    last_host: srv.host.clone(),
                    last_port: srv.port,
                    beacon_candidate: None,
                });
            if entry.last_host != srv.host || entry.last_port != srv.port {
                entry.last_host = srv.host.clone();
                entry.last_port = srv.port;
                entry.consecutive_failures = 0;
                entry.beacon_candidate = None;
                if !entry.in_flight {
                    entry.next_probe_at = now;
                }
            } else if selection_changed
                && snapshot.selected_server_id.as_deref() == Some(srv.id.as_str())
                && entry.last_connected != Some(true)
                && !entry.in_flight
            {
                entry.next_probe_at = now;
            }
        }
        prev_selected_id = snapshot.selected_server_id.clone();

        // 3. Trigger non-blocking UDP beacon fallback when offline servers may have changed LAN IP.
        let need_beacon = !beacon_in_flight
            && snapshot.discovery_port > 0
            && last_beacon_at
                .is_none_or(|t| now.saturating_duration_since(t) >= cfg.beacon_cooldown)
            && snapshot.remembered_servers.iter().any(|srv| {
                tracks.get(&srv.id).is_some_and(|t| {
                    !t.in_flight
                        && t.last_connected == Some(false)
                        && t.consecutive_failures >= cfg.beacon_after_failures
                })
            });
        if need_beacon {
            beacon_in_flight = true;
            let disc_port = snapshot.discovery_port;
            let listen_win = cfg.beacon_listen_window;
            let msg_tx_b = msg_tx.clone();
            let sig_b = Arc::clone(&signal);
            if std::thread::Builder::new()
                .name("lan-auto-beacon".to_owned())
                .spawn(move || {
                    let found = network::discover_lan_beacons(disc_port, listen_win);
                    let _ = msg_tx_b.send(MonitorMsg::Beacons(found));
                    notify_monitor_signal(&sig_b);
                })
                .is_err()
            {
                beacon_in_flight = false;
                last_beacon_at = Some(now);
            }
        }

        // 4. Spawn per-server probes for every due remembered server (parallel so sleeping hosts
        //    never stall reconnecting to a live server).
        let mut earliest_next: Option<Instant> = None;
        for srv in &snapshot.remembered_servers {
            if let Some(track) = tracks.get_mut(&srv.id) {
                if track.in_flight {
                    continue;
                }
                if now >= track.next_probe_at {
                    track.in_flight = true;
                    let (probe_host, probe_port) = track
                        .beacon_candidate
                        .take()
                        .unwrap_or_else(|| (srv.host.clone(), srv.port));
                    let server_id = srv.id.clone();
                    let auth_token = srv.auth_token.clone();
                    let connect_timeout = cfg.connect_timeout;
                    let total_timeout = cfg.total_timeout;
                    let msg_tx_p = msg_tx.clone();
                    let sig_p = Arc::clone(&signal);
                    if std::thread::Builder::new()
                        .name("lan-auto-probe".to_owned())
                        .spawn(move || {
                            let res = network::fetch_server_info_with_timeout(
                                &probe_host,
                                probe_port,
                                auth_token.as_deref(),
                                connect_timeout,
                                total_timeout,
                            );
                            let _ = msg_tx_p.send(MonitorMsg::Probe {
                                server_id,
                                host: probe_host,
                                port: probe_port,
                                auth_token,
                                result: res.map(Box::new),
                            });
                            notify_monitor_signal(&sig_p);
                        })
                        .is_err()
                    {
                        track.in_flight = false;
                        track.next_probe_at = now + cfg.offline_other_interval;
                        earliest_next = Some(match earliest_next {
                            Some(cur) => cur.min(track.next_probe_at),
                            None => track.next_probe_at,
                        });
                    }
                } else {
                    earliest_next = Some(match earliest_next {
                        Some(cur) => cur.min(track.next_probe_at),
                        None => track.next_probe_at,
                    });
                }
            }
        }

        // 5. Sleep cleanly on the condition variable until next deadline, target update, or probe reply.
        let (lock, cvar) = &*signal;
        let Ok(guard) = lock.lock() else {
            break;
        };
        if stop.load(Ordering::Relaxed) {
            break;
        }
        if *guard != seen_seq {
            seen_seq = *guard;
            continue;
        }
        if let Some(next_at) = earliest_next {
            let wait_dur = next_at
                .saturating_duration_since(Instant::now())
                .max(Duration::from_millis(10));
            if let Ok((new_guard, _)) = cvar.wait_timeout(guard, wait_dur) {
                seen_seq = *new_guard;
            }
        } else {
            // Either no remembered servers yet or all servers currently have probes in flight.
            // Wait until a probe completes, targets change, or stop is signalled.
            if let Ok(new_guard) = cvar.wait(guard) {
                seen_seq = *new_guard;
            }
        }
    }
}

impl State {
    pub(crate) fn toggle_menu(&mut self, tab: MenuTab) {
        self.cancel_active_rename();
        if self.active_menu == Some(tab) {
            self.active_menu = None;
        } else {
            self.active_menu = Some(tab);
            if tab == MenuTab::HuggingFace {
                if self.drawer_width < 420.0 {
                    self.drawer_width = 440.0;
                }
                if !self.hf_cache_loaded && !self.hf_cache_scanning {
                    self.spawn_scan_hf_cache();
                }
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
        self.kb_search = rune::TextEdit::new("");
        self.kb_article_id = article_id.to_owned();
        self.active_menu = Some(MenuTab::Help);
        if self.drawer_width < 380.0 {
            self.drawer_width = 410.0;
        }
    }

    pub(crate) fn sync_remote_monitor_targets(&self) {
        let next = RemoteMonitorTargets {
            remembered_servers: self.config.remembered_servers.clone(),
            selected_server_id: self
                .active_project
                .as_ref()
                .and_then(|h| h.project.system.execution_server_id.clone()),
            discovery_port: self.config.server.discovery_port,
        };
        let changed = match self.remote_monitor_targets.write() {
            Ok(mut guard) => {
                if *guard != next {
                    *guard = next;
                    true
                } else {
                    false
                }
            }
            Err(_) => false,
        };
        if changed {
            notify_monitor_signal(&self.remote_monitor.signal);
        }
    }

    pub(crate) fn spawn_remote_server_monitor(&mut self) {
        let Some(waker) = self.waker.clone() else {
            return;
        };
        self.sync_remote_monitor_targets();
        let targets = Arc::clone(&self.remote_monitor_targets);
        let signal = Arc::clone(&self.remote_monitor.signal);
        let stop = Arc::clone(&self.remote_monitor.stop);
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("lan-server-monitor", move || {
            run_remote_server_monitor_loop(
                targets,
                signal,
                stop,
                tx,
                move || waker(),
                RemoteMonitorConfig::default(),
            );
        });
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
                #[cfg(target_os = "macos")]
                let poll_interval = Duration::from_millis(1000);
                #[cfg(not(target_os = "macos"))]
                let poll_interval = Duration::from_millis(500);
                std::thread::sleep(poll_interval);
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
        self.spawn_check_dependencies_with_updates(false);
    }

    pub(crate) fn spawn_check_dependencies_with_updates(&mut self, check_updates: bool) {
        if self.dep_checking {
            return;
        }
        let Some(waker) = self.waker.clone() else {
            return;
        };
        self.dep_checking = true;
        if check_updates {
            self.dep_install_status =
                "Checking installed dependencies & available updates...".to_owned();
            self.status_text = self.dep_install_status.clone();
        }
        let configured_py = self
            .active_project
            .as_ref()
            .map(|h| h.project.system.python_bin.clone())
            .unwrap_or_else(|| crate::project::SystemConfig::default().python_bin);
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("deps-check", move || {
            let rep = deps::check_dependencies_with_updates(&configured_py, check_updates);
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
                !m.incomplete
                    && m.supported
                    && m.repo_id
                        .eq_ignore_ascii_case("black-forest-labs/FLUX.2-klein-4B")
            })
            .or_else(|| {
                self.hf_cached_models.iter().find(|m| {
                    !m.incomplete
                        && m.supported
                        && m.category == crate::hf::cache::ModelCategory::ImageGeneration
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
                    wi.prompt = "A cozy orange tabby cat curled up peacefully asleep on a soft woven rug in front of a crackling stone fireplace, warm golden firelight reflecting on its fur, shallow depth of field, photorealistic, high detail".to_owned();
                    wi.tuning.steps = 4;
                    wi.tuning.width = 1024;
                    wi.tuning.height = 1024;
                    wi.tuning.seed = 42;
                    handle.project.work_items.push(wi);
                    handle.project.enqueue_work_item("wi-cat-1");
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
        if rune::is_headless() {
            return;
        }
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
        let target_root =
            if path.file_name().and_then(|n| n.to_str()) == Some(crate::project::PROJECT_FILE) {
                path.parent()
                    .map(std::path::Path::to_path_buf)
                    .unwrap_or_else(|| path.clone())
            } else {
                path.clone()
            };
        if let Some(active) = self.active_project.as_ref()
            && active.root == target_root
        {
            self.status_text = format!("Project already open: {}", active.project.name);
            return;
        }
        let outgoing_save = self.take_dirty_outgoing_project();
        let Some(waker) = self.waker.clone() else {
            if let Some(out) = outgoing_save {
                let _ = out.project.save(&out.root);
            }
            return;
        };
        let tx = self.event_tx.clone();
        self.status_text = format!("Opening project {}...", path.display());
        let _ = rune::task::spawn("project-open", move || {
            if let Some(out) = outgoing_save
                && let Err(e) = out.project.save(&out.root)
            {
                let _ = tx.send(AppEvent::ProjectSaved {
                    autosave: true,
                    result: Err(e.to_string()),
                });
            }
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
        let outgoing_save = self.take_dirty_outgoing_project();
        let Some(waker) = self.waker.clone() else {
            if let Some(out) = outgoing_save {
                let _ = out.project.save(&out.root);
            }
            return;
        };
        let tx = self.event_tx.clone();
        self.status_text = format!("Creating project '{name}'...");
        let _ = rune::task::spawn("project-create", move || {
            if let Some(out) = outgoing_save
                && let Err(e) = out.project.save(&out.root)
            {
                let _ = tx.send(AppEvent::ProjectSaved {
                    autosave: true,
                    result: Err(e.to_string()),
                });
            }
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
            snap.auth_token =
                Some(self.config.server.auth_token.trim().to_owned()).filter(|s| !s.is_empty());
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
        if self.config.server.auth_token.trim().is_empty() {
            self.config.server.auth_token = config::generate_lan_auth_token();
            self.spawn_save_config();
        }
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

    pub(crate) fn regenerate_lan_auth_token(&mut self) {
        self.config.server.auth_token = config::generate_lan_auth_token();
        self.sync_node_snapshot();
        self.sync_settings_edits();
        self.spawn_save_config();
        self.status_text = "Generated a new LAN server access token".to_owned();
    }

    pub(crate) fn spawn_probe_remembered_server(&mut self, srv: RememberedServer) {
        self.remote_server_states
            .insert(srv.id.clone(), RemoteServerState::Connecting);
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("lan-probe-server", move || {
            let res = network::fetch_server_info(&srv.host, srv.port, srv.auth_token.as_deref());
            let _ = tx.send(AppEvent::RemoteServerProbed {
                remembered_id: Some(srv.id),
                host: srv.host,
                port: srv.port,
                auth_token: srv.auth_token,
                save_remembered: true,
                silent: false,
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
        let manual_token =
            Some(self.client_manual_token_edit.text.trim().to_owned()).filter(|s| !s.is_empty());
        self.status_text = format!("Connecting to {host}:{port}...");
        let Some(waker) = self.waker.clone() else {
            return;
        };
        let tx = self.event_tx.clone();
        let _ = rune::task::spawn("lan-connect-manual", move || {
            let res = network::fetch_server_info(&host, port, manual_token.as_deref());
            let _ = tx.send(AppEvent::RemoteServerProbed {
                remembered_id: None,
                host,
                port,
                auth_token: manual_token,
                save_remembered: true,
                silent: false,
                result: res,
            });
            waker();
        });
    }

    pub(crate) fn connect_discovered_server(&mut self, discovered: DiscoveredServer) {
        let existing_token = self
            .config
            .remembered_servers
            .iter()
            .find(|r| r.id == discovered.beacon.server_id)
            .and_then(|r| r.auth_token.clone())
            .or_else(|| {
                Some(self.client_manual_token_edit.text.trim().to_owned()).filter(|s| !s.is_empty())
            });
        if let Some(info) = discovered.info {
            let remembered = RememberedServer {
                id: info.server_id.clone(),
                name: info.server_name.clone(),
                host: discovered.host,
                port: info.port,
                last_gpu_summary: info.hardware.summary(),
                auth_token: existing_token,
            };
            self.config.upsert_remembered_server(remembered.clone());
            self.remote_server_states.insert(
                remembered.id.clone(),
                RemoteServerState::Connected(Box::new(info)),
            );
            self.sync_remote_monitor_targets();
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
                let res = network::fetch_server_info(&host, port, existing_token.as_deref());
                let _ = tx.send(AppEvent::RemoteServerProbed {
                    remembered_id: None,
                    host,
                    port,
                    auth_token: existing_token,
                    save_remembered: true,
                    silent: false,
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
        self.sync_remote_monitor_targets();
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
        self.flush_active_editor_into_project();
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
            directory: crate::config::user_home_dir(),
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
            directory: crate::config::user_home_dir(),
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
                        let raw_slug = slugify_folder_name(&stem);
                        let base_slug = if raw_slug.is_empty() {
                            "imported-project".to_owned()
                        } else {
                            raw_slug
                        };
                        let mut dest = parent.join(&base_slug);
                        if dest.exists() {
                            for n in 2..1000 {
                                let cand = parent.join(format!("{base_slug}-{n}"));
                                if !cand.exists() {
                                    dest = cand;
                                    break;
                                }
                            }
                        }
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
        let outgoing_save = self.take_dirty_outgoing_project();
        let Some(waker) = self.waker.clone() else {
            if let Some(out) = outgoing_save {
                let _ = out.project.save(&out.root);
            }
            return;
        };
        let tx = self.event_tx.clone();
        self.status_text = format!("Importing bundle into {}...", dest_dir.display());
        let _ = rune::task::spawn("bundle-import", move || {
            if let Some(out) = outgoing_save
                && let Err(e) = out.project.save(&out.root)
            {
                let _ = tx.send(AppEvent::ProjectSaved {
                    autosave: true,
                    result: Err(e.to_string()),
                });
            }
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
            self.sync_node_snapshot();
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
                    if self.lan_server.is_none()
                        || prev_srv.port != self.config.server.port
                        || prev_srv.discovery_port != self.config.server.discovery_port
                    {
                        self.start_lan_server();
                    }
                } else if self.lan_server.is_some() {
                    self.stop_lan_server();
                }
                self.status_text = "Applied application config JSON".to_owned();
                self.sync_remote_monitor_targets();
                self.spawn_save_config();
                self.spawn_scan_hf_cache();
                self.spawn_probe_all_remembered_servers();
            }
            Err(err) => {
                self.settings_json_error = Some(format!("Invalid AppConfig JSON: {err}"));
            }
        }
    }
}
