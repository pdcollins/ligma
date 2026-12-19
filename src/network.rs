//! LAN Client/Server execution engine:
//! - Shared local + remote `JobCoordinator` (serializes GPU jobs safely while exposing live queue state)
//! - Pure-Rust HTTP/1.1 LAN API server (`0.0.0.0:<port>`) + UDP LAN discovery responder
//! - LAN firewall/IP diagnostics & one-click LAN initialization helper
//! - Remote client discovery, server info polling, and streaming bundle job execution
//!
//! Always invoke blocking network calls off the Rune UI thread.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::bundle::{self, JobBundleSpec};
use crate::deps::DependencyReport;
use crate::hardware::{HardwareProfile, HardwareTier};
use crate::hf::cache::CachedModel;
use crate::project::{self, SystemConfig, WorkItem};
use crate::queue::{PlannedStep, WorkItemRunState};
use crate::worker::{self, QueueRunEvent};
use crate::workspace::ExecutionReport;

pub const DISCOVERY_MAGIC: &[u8] = b"LIGMA_DISCOVER_V1";
const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_JOB_BUNDLE_BYTES: u64 = 2 * 1024 * 1024 * 1024; // 2 GiB safety limit

static JOB_SEQ: AtomicU64 = AtomicU64::new(1);

// ---------------------------------------------------------------------------
// Hostname, LAN IP, and Firewall Initialization Helpers
// ---------------------------------------------------------------------------

pub fn local_hostname() -> String {
    for var in ["HOSTNAME", "COMPUTERNAME"] {
        if let Ok(val) = std::env::var(var)
            && !val.trim().is_empty()
        {
            return val.trim().to_owned();
        }
    }
    if let Ok(raw) = fs::read_to_string("/etc/hostname")
        && !raw.trim().is_empty()
    {
        return raw.trim().to_owned();
    }
    if let Ok(out) = Command::new("hostname").output()
        && out.status.success()
    {
        let s = String::from_utf8_lossy(&out.stdout).trim().to_owned();
        if !s.is_empty() {
            return s;
        }
    }
    "ligma-host".to_owned()
}

pub fn default_server_id(hostname: &str) -> String {
    let clean: String = hostname
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    let trimmed = clean.trim_matches('-');
    if trimmed.is_empty() {
        "srv-ligma".to_owned()
    } else {
        format!("srv-{trimmed}")
    }
}

/// Detects non-loopback local LAN IPv4 addresses without sending any network packets.
pub fn detect_lan_ipv4_addresses() -> Vec<String> {
    let mut ips = Vec::new();
    let mut seen = BTreeSet::new();

    // Primary route-table probe: UDP connect doesn't transmit packets, only queries OS routing.
    for probe_target in ["192.0.2.1:80", "10.255.255.255:80", "172.16.0.1:80"] {
        if let Ok(sock) = UdpSocket::bind("0.0.0.0:0")
            && sock.connect(probe_target).is_ok()
            && let Ok(SocketAddr::V4(v4)) = sock.local_addr()
        {
            let ip = v4.ip();
            if !ip.is_loopback() && !ip.is_unspecified() && !ip.is_link_local() {
                let s = ip.to_string();
                if seen.insert(s.clone()) {
                    ips.push(s);
                }
            }
        }
    }

    // Secondary OS enumeration (`ip` on Linux, `ifconfig` on macOS).
    #[cfg(target_os = "linux")]
    if let Ok(out) = Command::new("ip")
        .args(["-4", "-o", "addr", "show"])
        .output()
        && out.status.success()
    {
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            if let Some(after_inet) = line.split("inet ").nth(1)
                && let Some(cidr) = after_inet.split_whitespace().next()
                && let Some(ip_str) = cidr.split('/').next()
                && let Ok(ip) = ip_str.parse::<std::net::Ipv4Addr>()
                && !ip.is_loopback()
                && !ip.is_unspecified()
                && !ip.is_link_local()
                && seen.insert(ip_str.to_owned())
            {
                ips.push(ip_str.to_owned());
            }
        }
    }

    #[cfg(target_os = "macos")]
    if let Ok(out) = Command::new("ifconfig").output()
        && out.status.success()
    {
        for line in String::from_utf8_lossy(&out.stdout).lines() {
            let trimmed = line.trim();
            if let Some(rest) = trimmed.strip_prefix("inet ")
                && let Some(ip_str) = rest.split_whitespace().next()
                && let Ok(ip) = ip_str.parse::<std::net::Ipv4Addr>()
                && !ip.is_loopback()
                && !ip.is_unspecified()
                && !ip.is_link_local()
                && seen.insert(ip_str.to_owned())
            {
                ips.push(ip_str.to_owned());
            }
        }
    }

    ips
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LanSetupReport {
    pub checked: bool,
    pub lan_ips: Vec<String>,
    pub port: u16,
    pub discovery_port: u16,
    pub port_bindable: bool,
    pub firewall_tool: String,
    pub firewall_ready: bool,
    pub summary: String,
    pub manual_command: Option<String>,
}

fn check_port_available(port: u16, server_running_on_port: bool) -> bool {
    if server_running_on_port {
        return true;
    }
    TcpListener::bind(("0.0.0.0", port)).is_ok()
}

/// Inspects local LAN IPs, TCP port bindability, and OS firewall status.
pub fn check_lan_setup(
    port: u16,
    discovery_port: u16,
    server_running_on_port: bool,
) -> LanSetupReport {
    let lan_ips = detect_lan_ipv4_addresses();
    let port_bindable = check_port_available(port, server_running_on_port);

    #[cfg(target_os = "linux")]
    let (firewall_tool, firewall_ready, manual_command) = {
        if let Ok(out) = Command::new("ufw").arg("status").output()
            && out.status.success()
        {
            let txt = String::from_utf8_lossy(&out.stdout);
            if txt.to_ascii_lowercase().contains("status: active") {
                let tcp_ok =
                    txt.contains(&format!("{port}/tcp")) || txt.contains(&format!("{port} "));
                let udp_ok = txt.contains(&format!("{discovery_port}/udp"));
                let ready = tcp_ok && udp_ok;
                let cmd = (!ready).then(|| {
                    format!("sudo ufw allow {port}/tcp && sudo ufw allow {discovery_port}/udp")
                });
                ("ufw (active)".to_owned(), ready, cmd)
            } else {
                ("ufw (inactive)".to_owned(), true, None)
            }
        } else if let Ok(out) = Command::new("firewall-cmd").arg("--state").output()
            && out.status.success()
            && String::from_utf8_lossy(&out.stdout)
                .trim()
                .eq_ignore_ascii_case("running")
        {
            let tcp_ok = Command::new("firewall-cmd")
                .args(["--query-port", &format!("{port}/tcp")])
                .status()
                .is_ok_and(|s| s.success());
            let udp_ok = Command::new("firewall-cmd")
                .args(["--query-port", &format!("{discovery_port}/udp")])
                .status()
                .is_ok_and(|s| s.success());
            let ready = tcp_ok && udp_ok;
            let cmd = (!ready).then(|| {
                format!(
                    "sudo firewall-cmd --add-port={port}/tcp --add-port={discovery_port}/udp --permanent && sudo firewall-cmd --reload"
                )
            });
            ("firewalld (running)".to_owned(), ready, cmd)
        } else {
            ("None detected (open)".to_owned(), true, None)
        }
    };

    #[cfg(target_os = "macos")]
    let (firewall_tool, firewall_ready, manual_command) = {
        let state = Command::new("/usr/libexec/ApplicationFirewall/socketfilterfw")
            .arg("--getglobalstate")
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            .unwrap_or_default();
        if state.to_ascii_lowercase().contains("enabled") {
            (
                "macOS Firewall (enabled)".to_owned(),
                true,
                Some(
                    "When prompted by macOS, click Allow for incoming connections to ligma."
                        .to_owned(),
                ),
            )
        } else {
            ("macOS Firewall (off)".to_owned(), true, None)
        }
    };

    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let (firewall_tool, firewall_ready, manual_command) =
        ("Unknown".to_owned(), true, None::<String>);

    let ip_label = lan_ips
        .first()
        .map(|ip| format!("http://{ip}:{port}"))
        .unwrap_or_else(|| format!("http://127.0.0.1:{port} (no LAN IPv4 detected)"));

    let summary = if !port_bindable {
        format!("Port {port} is already in use by another process — choose a different port.")
    } else if !firewall_ready {
        format!(
            "LAN endpoint {ip_label} ready to bind, but {firewall_tool} may block ports {port}/tcp & {discovery_port}/udp."
        )
    } else {
        format!("LAN ready at {ip_label} ({firewall_tool}).")
    };

    LanSetupReport {
        checked: true,
        lan_ips,
        port,
        discovery_port,
        port_bindable,
        firewall_tool,
        firewall_ready,
        summary,
        manual_command,
    }
}

/// Runs LAN server initialization: verifies port binding and (on Linux with active `ufw` or
/// `firewalld`) attempts to open TCP `<port>` and UDP `<discovery_port>` via `pkexec`.
pub fn initialize_lan_access(
    port: u16,
    discovery_port: u16,
    server_running_on_port: bool,
) -> LanSetupReport {
    #[cfg_attr(not(target_os = "linux"), allow(unused_mut))]
    let mut report = check_lan_setup(port, discovery_port, server_running_on_port);

    #[cfg(target_os = "linux")]
    if !report.firewall_ready && report.port_bindable {
        if report.firewall_tool.starts_with("ufw") {
            let tcp_ok = Command::new("pkexec")
                .args(["ufw", "allow", &format!("{port}/tcp")])
                .status()
                .is_ok_and(|s| s.success());
            let udp_ok = Command::new("pkexec")
                .args(["ufw", "allow", &format!("{discovery_port}/udp")])
                .status()
                .is_ok_and(|s| s.success());
            report = check_lan_setup(port, discovery_port, server_running_on_port);
            if tcp_ok && udp_ok {
                report.summary = format!(
                    "Firewall configured via ufw for TCP {port} & UDP {discovery_port}. {}",
                    report.summary
                );
            } else {
                report.summary = format!(
                    "Could not auto-configure ufw (requires admin approval). Run manually: sudo ufw allow {port}/tcp && sudo ufw allow {discovery_port}/udp"
                );
            }
        } else if report.firewall_tool.starts_with("firewalld") {
            let ok = Command::new("pkexec")
                .args([
                    "firewall-cmd",
                    &format!("--add-port={port}/tcp"),
                    &format!("--add-port={discovery_port}/udp"),
                    "--permanent",
                ])
                .status()
                .is_ok_and(|s| s.success())
                && Command::new("pkexec")
                    .args(["firewall-cmd", "--reload"])
                    .status()
                    .is_ok_and(|s| s.success());
            report = check_lan_setup(port, discovery_port, server_running_on_port);
            if ok {
                report.summary = format!(
                    "Firewall configured via firewalld for TCP {port} & UDP {discovery_port}. {}",
                    report.summary
                );
            } else {
                report.summary = format!(
                    "Could not auto-configure firewalld. Run manually: sudo firewall-cmd --add-port={port}/tcp --add-port={discovery_port}/udp --permanent && sudo firewall-cmd --reload"
                );
            }
        }
    }

    report
}

// ---------------------------------------------------------------------------
// Wire DTOs (Server Info, Discovery Beacon, Shared Queue Snapshots)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum JobOwner {
    Local,
    Remote {
        client_name: String,
        client_addr: String,
    },
}

impl JobOwner {
    pub fn badge(&self) -> String {
        match self {
            JobOwner::Local => "LOCAL".to_owned(),
            JobOwner::Remote { client_name, .. } => format!("REMOTE: {client_name}"),
        }
    }

    pub fn is_remote(&self) -> bool {
        matches!(self, JobOwner::Remote { .. })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobPhase {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl JobPhase {
    pub fn label(self) -> &'static str {
        match self {
            JobPhase::Queued => "Queued",
            JobPhase::Running => "Running",
            JobPhase::Completed => "Done",
            JobPhase::Failed => "Failed",
            JobPhase::Cancelled => "Cancelled",
        }
    }

    pub fn is_active(self) -> bool {
        matches!(self, JobPhase::Queued | JobPhase::Running)
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedJobSummary {
    pub job_id: String,
    pub owner: JobOwner,
    pub project_name: String,
    pub phase: JobPhase,
    pub total_items: usize,
    pub completed_items: usize,
    pub failed_items: usize,
    pub active_item_name: Option<String>,
    pub active_message: String,
    pub active_step: u32,
    pub active_total: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RemoteOutputMeta {
    pub work_item_id: String,
    pub rel_path: String,
    pub size_bytes: u64,
    pub skipped: bool,
    pub elapsed_ms: u64,
    pub produced_item: WorkItem,
    pub upstream_items: Vec<WorkItem>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RemoteReferenceDescription {
    pub work_item_id: String,
    pub input_idx: usize,
    pub description: String,
    #[serde(default)]
    pub source_hash: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RemoteJobStatus {
    pub summary: QueuedJobSummary,
    pub item_states: BTreeMap<String, WorkItemRunState>,
    #[serde(default)]
    pub reference_descriptions: Vec<RemoteReferenceDescription>,
    pub expanded_prompts: BTreeMap<String, (String, Option<String>)>,
    pub reports: BTreeMap<String, ExecutionReport>,
    pub outputs: Vec<RemoteOutputMeta>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiscoveryBeacon {
    pub server_id: String,
    pub server_name: String,
    pub hostname: String,
    pub port: u16,
    pub gpu_summary: String,
    pub tier: HardwareTier,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ServerInfo {
    pub server_id: String,
    pub server_name: String,
    pub hostname: String,
    pub app_version: String,
    pub port: u16,
    pub hardware: HardwareProfile,
    pub deps: DependencyReport,
    pub cached_models: Vec<CachedModel>,
    pub queue: Vec<QueuedJobSummary>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DiscoveredServer {
    pub host: String,
    pub port: u16,
    pub beacon: DiscoveryBeacon,
    pub info: Option<ServerInfo>,
}

/// Live server-side node metadata updated by the UI whenever local hardware/deps/cache/auth changes.
#[derive(Clone, Debug)]
pub struct LocalNodeSnapshot {
    pub server_id: String,
    pub server_name: String,
    pub hostname: String,
    pub port: u16,
    pub hardware: HardwareProfile,
    pub deps: DependencyReport,
    pub cached_models: Vec<CachedModel>,
    pub hf_token: Option<String>,
    pub hf_home: Option<PathBuf>,
}

impl Default for LocalNodeSnapshot {
    fn default() -> Self {
        let hostname = local_hostname();
        Self {
            server_id: default_server_id(&hostname),
            server_name: hostname.clone(),
            hostname,
            port: crate::config::DEFAULT_SERVER_PORT,
            hardware: HardwareProfile::default(),
            deps: DependencyReport::default(),
            cached_models: Vec::new(),
            hf_token: None,
            hf_home: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Shared Local + Remote JobCoordinator (Serialized GPU Execution Queue)
// ---------------------------------------------------------------------------

struct JobRecord {
    summary: QueuedJobSummary,
    item_states: BTreeMap<String, WorkItemRunState>,
    reference_descriptions: Vec<RemoteReferenceDescription>,
    expanded_prompts: BTreeMap<String, (String, Option<String>)>,
    reports: BTreeMap<String, ExecutionReport>,
    outputs: Vec<RemoteOutputMeta>,
    cancel: Arc<AtomicBool>,
    staging_dir: Option<PathBuf>,
}

type LocalEventCallback = Box<dyn FnMut(QueueRunEvent) + Send>;

struct PendingJobTask {
    job_id: String,
    project_root: PathBuf,
    system: SystemConfig,
    steps: Vec<PlannedStep>,
    cancel: Arc<AtomicBool>,
    local_cb: Option<LocalEventCallback>,
}

struct CoordinatorInner {
    pending: VecDeque<PendingJobTask>,
    order: Vec<String>,
    records: HashMap<String, JobRecord>,
    shutdown: bool,
}

type QueueNotifyFn = Arc<Mutex<Option<Box<dyn Fn() + Send + Sync>>>>;

/// Thread-safe unified execution queue that serializes BOTH local user jobs and incoming
/// remote LAN client jobs onto one GPU execution loop so models never collide in VRAM.
pub struct JobCoordinator {
    inner: Arc<(Mutex<CoordinatorInner>, Condvar)>,
    notify: QueueNotifyFn,
    _worker: Option<JoinHandle<()>>,
}

impl JobCoordinator {
    pub fn new(node: Arc<RwLock<LocalNodeSnapshot>>) -> Arc<Self> {
        let inner = Arc::new((
            Mutex::new(CoordinatorInner {
                pending: VecDeque::new(),
                order: Vec::new(),
                records: HashMap::new(),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let notify: QueueNotifyFn = Arc::new(Mutex::new(None));

        let inner_bg = Arc::clone(&inner);
        let node_bg = Arc::clone(&node);
        let notify_bg = Arc::clone(&notify);
        let handle = std::thread::Builder::new()
            .name("ligma-job-coordinator".to_owned())
            .spawn(move || Self::worker_loop(inner_bg, node_bg, notify_bg))
            .ok();

        Arc::new(Self {
            inner,
            notify,
            _worker: handle,
        })
    }

    pub fn set_notifier<F: Fn() + Send + Sync + 'static>(&self, f: F) {
        if let Ok(mut guard) = self.notify.lock() {
            *guard = Some(Box::new(f));
        }
    }

    fn fire_notify(notify: &QueueNotifyFn) {
        if let Ok(guard) = notify.lock()
            && let Some(cb) = guard.as_ref()
        {
            cb();
        }
    }

    fn next_job_id(prefix: &str) -> String {
        let seq = JOB_SEQ.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-{seq:04}")
    }

    /// Enqueues a local project run onto the shared GPU coordinator.
    pub fn enqueue_local<F>(
        &self,
        project_root: PathBuf,
        project_name: String,
        system: SystemConfig,
        steps: Vec<PlannedStep>,
        on_event: F,
    ) -> (String, Arc<AtomicBool>)
    where
        F: FnMut(QueueRunEvent) + Send + 'static,
    {
        let job_id = Self::next_job_id("local");
        let cancel = Arc::new(AtomicBool::new(false));
        let mut item_states = BTreeMap::new();
        for s in &steps {
            item_states.insert(s.item.id.clone(), WorkItemRunState::Queued);
        }

        let summary = QueuedJobSummary {
            job_id: job_id.clone(),
            owner: JobOwner::Local,
            project_name,
            phase: JobPhase::Queued,
            total_items: steps.len(),
            completed_items: 0,
            failed_items: 0,
            active_item_name: None,
            active_message: "Waiting in queue...".to_owned(),
            active_step: 0,
            active_total: 0,
        };

        let (lock, cv) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            guard.order.push(job_id.clone());
            guard.records.insert(
                job_id.clone(),
                JobRecord {
                    summary,
                    item_states,
                    reference_descriptions: Vec::new(),
                    expanded_prompts: BTreeMap::new(),
                    reports: BTreeMap::new(),
                    outputs: Vec::new(),
                    cancel: Arc::clone(&cancel),
                    staging_dir: None,
                },
            );
            guard.pending.push_back(PendingJobTask {
                job_id: job_id.clone(),
                project_root,
                system,
                steps,
                cancel: Arc::clone(&cancel),
                local_cb: Some(Box::new(on_event)),
            });
            cv.notify_one();
        }
        Self::fire_notify(&self.notify);
        (job_id, cancel)
    }

    /// Enqueues an incoming remote LAN client job unpacked into `staging_dir`.
    pub fn enqueue_remote(
        &self,
        client_addr: String,
        staging_dir: PathBuf,
        mut spec: JobBundleSpec,
    ) -> String {
        let job_id = Self::next_job_id("remote");
        let cancel = Arc::new(AtomicBool::new(false));

        // Normalize python_bin for the server host (e.g. macOS client path -> Linux server .venv).
        let py = spec.system.python_bin.trim();
        if py.is_empty() || (!Path::new(py).is_file() && (py.contains('/') || py.contains('\\'))) {
            spec.system.python_bin = ".venv/bin/python".to_owned();
        }
        // Always execute locally on this server host.
        spec.system.execution_server_id = None;

        let mut item_states = BTreeMap::new();
        for s in &spec.steps {
            item_states.insert(s.item.id.clone(), WorkItemRunState::Queued);
        }

        let summary = QueuedJobSummary {
            job_id: job_id.clone(),
            owner: JobOwner::Remote {
                client_name: if spec.client_name.trim().is_empty() {
                    client_addr.clone()
                } else {
                    spec.client_name.clone()
                },
                client_addr,
            },
            project_name: spec.project_name.clone(),
            phase: JobPhase::Queued,
            total_items: spec.steps.len(),
            completed_items: 0,
            failed_items: 0,
            active_item_name: None,
            active_message: "Queued from LAN client...".to_owned(),
            active_step: 0,
            active_total: 0,
        };

        let (lock, cv) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            guard.order.push(job_id.clone());
            guard.records.insert(
                job_id.clone(),
                JobRecord {
                    summary,
                    item_states,
                    reference_descriptions: Vec::new(),
                    expanded_prompts: BTreeMap::new(),
                    reports: BTreeMap::new(),
                    outputs: Vec::new(),
                    cancel: Arc::clone(&cancel),
                    staging_dir: Some(staging_dir.clone()),
                },
            );
            guard.pending.push_back(PendingJobTask {
                job_id: job_id.clone(),
                project_root: staging_dir,
                system: spec.system,
                steps: spec.steps,
                cancel,
                local_cb: None,
            });
            cv.notify_one();
        }
        Self::fire_notify(&self.notify);
        job_id
    }

    pub fn cancel_job(&self, job_id: &str) -> bool {
        let mut found = false;
        let (lock, _) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            if let Some(rec) = guard.records.get_mut(job_id) {
                found = true;
                rec.cancel.store(true, Ordering::Relaxed);
                if rec.summary.phase == JobPhase::Queued {
                    rec.summary.phase = JobPhase::Cancelled;
                    rec.summary.active_message = "Cancelled before start".to_owned();
                } else if rec.summary.phase == JobPhase::Running {
                    rec.summary.active_message = "Cancelling...".to_owned();
                }
            }
            // If still waiting in pending queue, drop it immediately and notify local callback.
            if let Some(pos) = guard.pending.iter().position(|t| t.job_id == job_id)
                && let Some(mut task) = guard.pending.remove(pos)
                && let Some(cb) = task.local_cb.as_mut()
            {
                cb(QueueRunEvent::QueueCancelled);
            }
        }
        if found {
            Self::fire_notify(&self.notify);
        }
        found
    }

    pub fn snapshot_queue(&self) -> Vec<QueuedJobSummary> {
        let (lock, _) = &*self.inner;
        let Ok(guard) = lock.lock() else {
            return Vec::new();
        };
        guard
            .order
            .iter()
            .filter_map(|id| guard.records.get(id).map(|r| r.summary.clone()))
            .collect()
    }

    pub fn has_active_job(&self) -> bool {
        let (lock, _) = &*self.inner;
        let Ok(guard) = lock.lock() else {
            return false;
        };
        guard.records.values().any(|r| r.summary.phase.is_active())
    }

    pub fn clear_finished(&self) {
        let (lock, _) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            let mut to_remove = Vec::new();
            for (id, rec) in &guard.records {
                if !rec.summary.phase.is_active() {
                    to_remove.push(id.clone());
                }
            }
            let removed_set: BTreeSet<String> = to_remove.into_iter().collect();
            for id in &removed_set {
                if let Some(rec) = guard.records.remove(id)
                    && let Some(dir) = rec.staging_dir
                {
                    let _ = fs::remove_dir_all(dir);
                }
            }
            guard.order.retain(|id| !removed_set.contains(id));
        }
        Self::fire_notify(&self.notify);
    }

    pub fn get_remote_job_status(&self, job_id: &str) -> Option<RemoteJobStatus> {
        let (lock, _) = &*self.inner;
        let guard = lock.lock().ok()?;
        let rec = guard.records.get(job_id)?;
        Some(RemoteJobStatus {
            summary: rec.summary.clone(),
            item_states: rec.item_states.clone(),
            reference_descriptions: rec.reference_descriptions.clone(),
            expanded_prompts: rec.expanded_prompts.clone(),
            reports: rec.reports.clone(),
            outputs: rec.outputs.clone(),
        })
    }

    pub fn get_remote_job_staging_dir(&self, job_id: &str) -> Option<PathBuf> {
        let (lock, _) = &*self.inner;
        let guard = lock.lock().ok()?;
        guard.records.get(job_id)?.staging_dir.clone()
    }

    pub fn cleanup_remote_job(&self, job_id: &str) -> bool {
        let (lock, _) = &*self.inner;
        let Ok(mut guard) = lock.lock() else {
            return false;
        };
        if let Some(rec) = guard.records.get_mut(job_id) {
            if rec.summary.phase.is_active() {
                return false;
            }
            if let Some(dir) = rec.staging_dir.take() {
                let _ = fs::remove_dir_all(dir);
            }
            return true;
        }
        false
    }

    fn worker_loop(
        inner: Arc<(Mutex<CoordinatorInner>, Condvar)>,
        node: Arc<RwLock<LocalNodeSnapshot>>,
        notify: QueueNotifyFn,
    ) {
        let (lock, cv) = &*inner;
        loop {
            let mut task = {
                let Ok(mut guard) = lock.lock() else {
                    return;
                };
                while guard.pending.is_empty() && !guard.shutdown {
                    guard = match cv.wait(guard) {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                }
                if guard.shutdown {
                    return;
                }
                let Some(task) = guard.pending.pop_front() else {
                    continue;
                };
                if let Some(rec) = guard.records.get_mut(&task.job_id) {
                    rec.summary.phase = JobPhase::Running;
                    rec.summary.active_message = "Starting...".to_owned();
                }
                task
            };
            Self::fire_notify(&notify);

            let (hf_token, hf_home) = node
                .read()
                .map(|n| (n.hf_token.clone(), n.hf_home.clone()))
                .unwrap_or((None, None));

            let item_names: HashMap<String, String> = task
                .steps
                .iter()
                .map(|s| (s.item.id.clone(), s.item.name.clone()))
                .collect();

            let job_id = task.job_id.clone();
            worker::run_queue_blocking(
                &task.project_root,
                &task.system,
                &task.steps,
                hf_token.as_deref(),
                hf_home.as_deref(),
                &task.cancel,
                |ev| {
                    if let Ok(mut guard) = lock.lock()
                        && let Some(rec) = guard.records.get_mut(&job_id)
                    {
                        match &ev {
                            QueueRunEvent::ItemStarted { work_item_id } => {
                                rec.item_states.insert(
                                    work_item_id.clone(),
                                    WorkItemRunState::Running {
                                        step: 0,
                                        total: 0,
                                        message: "Starting...".to_owned(),
                                    },
                                );
                                rec.summary.active_item_name =
                                    item_names.get(work_item_id).cloned();
                                rec.summary.active_message = "Starting...".to_owned();
                                rec.summary.active_step = 0;
                                rec.summary.active_total = 0;
                            }
                            QueueRunEvent::ItemStatus {
                                work_item_id,
                                message,
                            } => {
                                rec.item_states.insert(
                                    work_item_id.clone(),
                                    WorkItemRunState::Running {
                                        step: 0,
                                        total: 0,
                                        message: message.clone(),
                                    },
                                );
                                rec.summary.active_item_name =
                                    item_names.get(work_item_id).cloned();
                                rec.summary.active_message = message.clone();
                            }
                            QueueRunEvent::ItemReferenceDescribed {
                                work_item_id,
                                input_idx,
                                description,
                                source_hash,
                            } => {
                                rec.reference_descriptions.retain(|r| {
                                    !(r.work_item_id == *work_item_id && r.input_idx == *input_idx)
                                });
                                rec.reference_descriptions.push(RemoteReferenceDescription {
                                    work_item_id: work_item_id.clone(),
                                    input_idx: *input_idx,
                                    description: description.clone(),
                                    source_hash: source_hash.clone(),
                                });
                                rec.summary.active_item_name =
                                    item_names.get(work_item_id).cloned();
                                rec.summary.active_message =
                                    format!("Described reference #{}", input_idx + 1);
                            }
                            QueueRunEvent::ItemPromptExpanded {
                                work_item_id,
                                expanded_prompt,
                                expanded_negative_prompt,
                            } => {
                                rec.expanded_prompts.insert(
                                    work_item_id.clone(),
                                    (expanded_prompt.clone(), expanded_negative_prompt.clone()),
                                );
                            }
                            QueueRunEvent::ItemProgress {
                                work_item_id,
                                step,
                                total,
                                message,
                            } => {
                                rec.item_states.insert(
                                    work_item_id.clone(),
                                    WorkItemRunState::Running {
                                        step: *step,
                                        total: *total,
                                        message: message.clone(),
                                    },
                                );
                                rec.summary.active_item_name =
                                    item_names.get(work_item_id).cloned();
                                rec.summary.active_message = message.clone();
                                rec.summary.active_step = *step;
                                rec.summary.active_total = *total;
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
                                rec.item_states.insert(
                                    work_item_id.clone(),
                                    if *skipped {
                                        WorkItemRunState::Skipped
                                    } else {
                                        WorkItemRunState::Completed
                                    },
                                );
                                rec.summary.completed_items += 1;
                                rec.summary.active_message = format!("Completed {output_path}");
                                rec.outputs.push(RemoteOutputMeta {
                                    work_item_id: work_item_id.clone(),
                                    rel_path: output_path.clone(),
                                    size_bytes: *size_bytes,
                                    skipped: *skipped,
                                    elapsed_ms: *elapsed_ms,
                                    produced_item: (**produced_item).clone(),
                                    upstream_items: upstream_items.clone(),
                                });
                            }
                            QueueRunEvent::ItemFailed {
                                work_item_id,
                                message,
                                report,
                            } => {
                                rec.item_states.insert(
                                    work_item_id.clone(),
                                    WorkItemRunState::Failed(message.clone()),
                                );
                                rec.reports.insert(work_item_id.clone(), report.clone());
                                rec.summary.failed_items += 1;
                                rec.summary.active_message = format!("Failed: {message}");
                            }
                            QueueRunEvent::QueueFinished { completed, failed } => {
                                rec.summary.completed_items = *completed;
                                rec.summary.failed_items = *failed;
                                rec.summary.phase = if *failed > 0 && *completed == 0 {
                                    JobPhase::Failed
                                } else {
                                    JobPhase::Completed
                                };
                                rec.summary.active_item_name = None;
                                rec.summary.active_message =
                                    format!("{completed} done, {failed} failed");
                            }
                            QueueRunEvent::QueueCancelled => {
                                rec.summary.phase = JobPhase::Cancelled;
                                rec.summary.active_item_name = None;
                                rec.summary.active_message = "Cancelled".to_owned();
                            }
                        }
                    }

                    if let Some(cb) = task.local_cb.as_mut() {
                        cb(ev);
                    }
                    Self::fire_notify(&notify);
                },
            );
        }
    }
}

impl Drop for JobCoordinator {
    fn drop(&mut self) {
        let (lock, cv) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            guard.shutdown = true;
            for rec in guard.records.values() {
                rec.cancel.store(true, Ordering::Relaxed);
            }
            cv.notify_all();
        }
    }
}

// ---------------------------------------------------------------------------
// LAN HTTP/1.1 Server + UDP Discovery Responder
// ---------------------------------------------------------------------------

pub struct LanServerHandle {
    pub port: u16,
    pub discovery_port: u16,
    pub discovery_active: bool,
    stop: Arc<AtomicBool>,
    http_thread: Option<JoinHandle<()>>,
    udp_thread: Option<JoinHandle<()>>,
}

impl LanServerHandle {
    pub fn start(
        port: u16,
        discovery_port: u16,
        node: Arc<RwLock<LocalNodeSnapshot>>,
        coordinator: Arc<JobCoordinator>,
    ) -> Result<Self, String> {
        let listener = TcpListener::bind(("0.0.0.0", port))
            .map_err(|e| format!("Failed to bind LAN server on 0.0.0.0:{port}: {e}"))?;
        let actual_port = listener.local_addr().map(|a| a.port()).unwrap_or(port);
        listener
            .set_nonblocking(true)
            .map_err(|e| format!("Failed to configure non-blocking listener: {e}"))?;

        if let Ok(mut n) = node.write() {
            n.port = actual_port;
        }

        let stop = Arc::new(AtomicBool::new(false));

        // Optional UDP LAN discovery responder (non-fatal if discovery port is busy).
        let (udp_thread, discovery_active, actual_disc_port) =
            match UdpSocket::bind(("0.0.0.0", discovery_port)) {
                Ok(sock) => {
                    let bound_disc = sock
                        .local_addr()
                        .map(|a| a.port())
                        .unwrap_or(discovery_port);
                    let _ = sock.set_read_timeout(Some(Duration::from_millis(200)));
                    let stop_u = Arc::clone(&stop);
                    let node_u = Arc::clone(&node);
                    let handle = std::thread::Builder::new()
                        .name("ligma-lan-discovery".to_owned())
                        .spawn(move || udp_discovery_loop(sock, stop_u, node_u))
                        .ok();
                    (handle, true, bound_disc)
                }
                Err(_) => (None, false, discovery_port),
            };

        let stop_h = Arc::clone(&stop);
        let node_h = Arc::clone(&node);
        let coord_h = Arc::clone(&coordinator);
        let http_thread = std::thread::Builder::new()
            .name("ligma-lan-http".to_owned())
            .spawn(move || http_accept_loop(listener, stop_h, node_h, coord_h))
            .map_err(|e| format!("Failed to spawn HTTP accept thread: {e}"))?;

        Ok(Self {
            port: actual_port,
            discovery_port: actual_disc_port,
            discovery_active,
            stop,
            http_thread: Some(http_thread),
            udp_thread,
        })
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.http_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.udp_thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for LanServerHandle {
    fn drop(&mut self) {
        self.stop();
    }
}

fn udp_discovery_loop(
    sock: UdpSocket,
    stop: Arc<AtomicBool>,
    node: Arc<RwLock<LocalNodeSnapshot>>,
) {
    let mut buf = [0u8; 512];
    while !stop.load(Ordering::Relaxed) {
        match sock.recv_from(&mut buf) {
            Ok((n, peer)) => {
                if n >= DISCOVERY_MAGIC.len() && &buf[..DISCOVERY_MAGIC.len()] == DISCOVERY_MAGIC {
                    let beacon = node.read().ok().map(|snap| DiscoveryBeacon {
                        server_id: snap.server_id.clone(),
                        server_name: snap.server_name.clone(),
                        hostname: snap.hostname.clone(),
                        port: snap.port,
                        gpu_summary: snap.hardware.summary(),
                        tier: snap.hardware.tier,
                    });
                    if let Some(b) = beacon
                        && let Ok(payload) = serde_json::to_vec(&b)
                    {
                        let _ = sock.send_to(&payload, peer);
                    }
                }
            }
            Err(e)
                if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::TimedOut => {
            }
            Err(_) => {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

fn http_accept_loop(
    listener: TcpListener,
    stop: Arc<AtomicBool>,
    node: Arc<RwLock<LocalNodeSnapshot>>,
    coordinator: Arc<JobCoordinator>,
) {
    while !stop.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((stream, peer)) => {
                let node_c = Arc::clone(&node);
                let coord_c = Arc::clone(&coordinator);
                let _ = std::thread::Builder::new()
                    .name("ligma-lan-conn".to_owned())
                    .spawn(move || handle_http_connection(stream, peer, node_c, coord_c));
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(_) => {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }
}

struct ParsedHttpHead {
    method: String,
    target: String,
    content_length: Option<u64>,
    chunked: bool,
}

fn read_http_head<R: BufRead>(reader: &mut R) -> Result<ParsedHttpHead, String> {
    let mut request_line = String::new();
    let n = reader
        .read_line(&mut request_line)
        .map_err(|e| format!("failed reading request line: {e}"))?;
    if n == 0 {
        return Err("empty connection".to_owned());
    }
    let parts: Vec<&str> = request_line.split_whitespace().collect();
    if parts.len() < 2 {
        return Err("malformed HTTP request line".to_owned());
    }
    let method = parts[0].to_ascii_uppercase();
    let target = parts[1].to_owned();

    let mut total_bytes = n;
    let mut content_length = None;
    let mut chunked = false;
    loop {
        let mut line = String::new();
        let read = reader
            .read_line(&mut line)
            .map_err(|e| format!("failed reading header: {e}"))?;
        if read == 0 {
            break;
        }
        total_bytes += read;
        if total_bytes > MAX_HTTP_HEADER_BYTES {
            return Err("HTTP headers too large".to_owned());
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            let key = name.trim();
            if key.eq_ignore_ascii_case("content-length")
                && let Ok(len) = val.trim().parse::<u64>()
            {
                content_length = Some(len);
            } else if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
        }
    }

    Ok(ParsedHttpHead {
        method,
        target,
        content_length,
        chunked,
    })
}

/// Streaming HTTP/1.1 `Transfer-Encoding: chunked` body decoder.
struct ChunkedBodyReader<R: BufRead> {
    inner: R,
    remaining_in_chunk: usize,
    total_read: u64,
    max_bytes: u64,
    finished: bool,
}

impl<R: BufRead> ChunkedBodyReader<R> {
    fn new(inner: R, max_bytes: u64) -> Self {
        Self {
            inner,
            remaining_in_chunk: 0,
            total_read: 0,
            max_bytes,
            finished: false,
        }
    }

    fn read_next_chunk_size(&mut self) -> io::Result<usize> {
        let mut line = String::new();
        let n = self.inner.read_line(&mut line)?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "unexpected EOF in chunked body",
            ));
        }
        let hex = line.trim().split(';').next().unwrap_or("").trim();
        usize::from_str_radix(hex, 16)
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid chunk size"))
    }
}

impl<R: BufRead> Read for ChunkedBodyReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if self.finished {
            return Ok(0);
        }
        if self.remaining_in_chunk == 0 {
            let sz = self.read_next_chunk_size()?;
            if sz == 0 {
                self.finished = true;
                // Drain trailing CRLF/trailers.
                let mut trailer = String::new();
                let _ = self.inner.read_line(&mut trailer);
                return Ok(0);
            }
            self.remaining_in_chunk = sz;
        }
        let max_len = buf.len().min(self.remaining_in_chunk);
        let n = self.inner.read(&mut buf[..max_len])?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "truncated HTTP chunk",
            ));
        }
        self.remaining_in_chunk -= n;
        self.total_read = self.total_read.saturating_add(n as u64);
        if self.total_read > self.max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "chunked body exceeded max limit",
            ));
        }
        if self.remaining_in_chunk == 0 {
            let mut crlf = [0u8; 2];
            self.inner.read_exact(&mut crlf)?;
        }
        Ok(n)
    }
}

fn write_http_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn write_json_response<T: Serialize>(stream: &mut TcpStream, status: &str, value: &T) {
    match serde_json::to_vec(value) {
        Ok(bytes) => {
            let _ = write_http_response(stream, status, "application/json", &bytes);
        }
        Err(e) => {
            let _ = write_http_response(
                stream,
                "500 Internal Server Error",
                "text/plain",
                format!("serialization error: {e}").as_bytes(),
            );
        }
    }
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(val) = u8::from_str_radix(hex, 16)
        {
            out.push(val);
            i += 3;
            continue;
        }
        if bytes[i] == b'+' {
            out.push(b' ');
        } else {
            out.push(bytes[i]);
        }
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn percent_encode_query(input: &str) -> String {
    let mut out = String::with_capacity(input.len() + 8);
    for b in input.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'/' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return Some(percent_decode(v));
        }
    }
    None
}

fn handle_http_connection(
    stream: TcpStream,
    peer: SocketAddr,
    node: Arc<RwLock<LocalNodeSnapshot>>,
    coordinator: Arc<JobCoordinator>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(60)));

    let Ok(mut writer_stream) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(stream);
    let head = match read_http_head(&mut reader) {
        Ok(h) => h,
        Err(_) => return,
    };

    let (path, query) = head
        .target
        .split_once('?')
        .unwrap_or((head.target.as_str(), ""));

    match (head.method.as_str(), path) {
        ("GET", "/api/v1/info") => {
            let snap = node.read().map(|g| g.clone()).unwrap_or_default();
            let info = ServerInfo {
                server_id: snap.server_id,
                server_name: snap.server_name,
                hostname: snap.hostname,
                app_version: env!("CARGO_PKG_VERSION").to_owned(),
                port: snap.port,
                hardware: snap.hardware,
                deps: snap.deps,
                cached_models: snap.cached_models,
                queue: coordinator.snapshot_queue(),
            };
            write_json_response(&mut writer_stream, "200 OK", &info);
        }
        ("GET", "/api/v1/queue") => {
            let queue = coordinator.snapshot_queue();
            write_json_response(&mut writer_stream, "200 OK", &queue);
        }
        ("POST", "/api/v1/vision-describe") => {
            if coordinator.has_active_job() {
                let _ = write_http_response(
                    &mut writer_stream,
                    "409 Conflict",
                    "text/plain",
                    b"Server GPU is busy running a queued job; wait for it to finish or cancel it first.",
                );
                return;
            }
            let _ = writer_stream.set_write_timeout(Some(Duration::from_secs(300)));
            let max_bytes: u64 = 32 * 1024 * 1024;
            let mut body_bytes = Vec::new();
            let read_ok = if let Some(len) = head.content_length
                && len > 0
                && len <= max_bytes
            {
                reader.take(len).read_to_end(&mut body_bytes).is_ok()
            } else {
                false
            };
            if !read_ok {
                let _ = write_http_response(
                    &mut writer_stream,
                    "400 Bad Request",
                    "text/plain",
                    b"invalid or oversized vision-describe request body",
                );
                return;
            }
            let Ok(req) = serde_json::from_slice::<RemoteVisionDescribeRequest>(&body_bytes) else {
                let _ = write_http_response(
                    &mut writer_stream,
                    "400 Bad Request",
                    "text/plain",
                    b"invalid JSON for vision-describe",
                );
                return;
            };
            let Ok(img_bytes) = crate::prompt_expand::decode_base64(&req.image_b64) else {
                let _ = write_http_response(
                    &mut writer_stream,
                    "400 Bad Request",
                    "text/plain",
                    b"invalid base64 image payload",
                );
                return;
            };
            let ext = match req.image_ext.to_ascii_lowercase().as_str() {
                "jpg" | "jpeg" => "jpg",
                "webp" => "webp",
                "gif" => "gif",
                _ => "png",
            };
            let tmp_img = std::env::temp_dir().join(format!(
                "ligma-remote-ref-{}.{ext}",
                crate::project::new_uuid_v4()
            ));
            if let Err(e) = fs::write(&tmp_img, &img_bytes) {
                let resp = RemoteVisionDescribeResponse {
                    ok: false,
                    description: None,
                    summary: Some(format!("Server failed to stage reference image: {e}")),
                    details: None,
                };
                write_json_response(&mut writer_stream, "500 Internal Server Error", &resp);
                return;
            }
            let snap = node.read().map(|g| g.clone()).unwrap_or_default();
            let hub_dir = crate::hf::cache::resolve_hf_hub_dir(snap.hf_home.as_deref());
            let cancel = Arc::new(AtomicBool::new(false));
            let res = crate::prompt_expand::describe_single_reference_image(
                &req.vision_llm,
                &hub_dir,
                snap.hf_token.as_deref(),
                &tmp_img,
                req.adapter,
                req.ref_idx,
                &req.role_label,
                &cancel,
            );
            let _ = fs::remove_file(&tmp_img);
            match res {
                Ok(desc) => {
                    let resp = RemoteVisionDescribeResponse {
                        ok: true,
                        description: Some(desc),
                        summary: None,
                        details: None,
                    };
                    write_json_response(&mut writer_stream, "200 OK", &resp);
                }
                Err(fail) => {
                    let resp = RemoteVisionDescribeResponse {
                        ok: false,
                        description: None,
                        summary: Some(fail.summary),
                        details: Some(fail.details),
                    };
                    write_json_response(&mut writer_stream, "200 OK", &resp);
                }
            }
        }
        ("POST", "/api/v1/expand-prompt") => {
            if coordinator.has_active_job() {
                let _ = write_http_response(
                    &mut writer_stream,
                    "409 Conflict",
                    "text/plain",
                    b"Server GPU is busy running a queued job; wait for it to finish or cancel it first.",
                );
                return;
            }
            let _ = writer_stream.set_write_timeout(Some(Duration::from_secs(300)));
            let max_bytes: u64 = 4 * 1024 * 1024;
            let mut body_bytes = Vec::new();
            let read_ok = if let Some(len) = head.content_length
                && len > 0
                && len <= max_bytes
            {
                reader.take(len).read_to_end(&mut body_bytes).is_ok()
            } else {
                false
            };
            if !read_ok {
                let _ = write_http_response(
                    &mut writer_stream,
                    "400 Bad Request",
                    "text/plain",
                    b"invalid or oversized expand-prompt request body",
                );
                return;
            }
            let Ok(req) = serde_json::from_slice::<RemoteExpandPromptRequest>(&body_bytes) else {
                let _ = write_http_response(
                    &mut writer_stream,
                    "400 Bad Request",
                    "text/plain",
                    b"invalid JSON for expand-prompt",
                );
                return;
            };
            let snap = node.read().map(|g| g.clone()).unwrap_or_default();
            let hub_dir = crate::hf::cache::resolve_hf_hub_dir(snap.hf_home.as_deref());
            let cancel = Arc::new(AtomicBool::new(false));
            let res = crate::prompt_expand::expand_single_work_item_prompt(
                &req.local_llm,
                &hub_dir,
                snap.hf_token.as_deref(),
                &req.item,
                &cancel,
            );
            match res {
                Ok(exp) => {
                    let resp = RemoteExpandPromptResponse {
                        ok: true,
                        prompt: Some(exp.prompt),
                        negative_prompt: exp.negative_prompt,
                        summary: None,
                        details: None,
                    };
                    write_json_response(&mut writer_stream, "200 OK", &resp);
                }
                Err(fail) => {
                    let resp = RemoteExpandPromptResponse {
                        ok: false,
                        prompt: None,
                        negative_prompt: None,
                        summary: Some(fail.summary),
                        details: Some(fail.details),
                    };
                    write_json_response(&mut writer_stream, "200 OK", &resp);
                }
            }
        }
        ("POST", "/api/v1/jobs") => {
            let _ = reader
                .get_ref()
                .set_read_timeout(Some(Duration::from_secs(300)));
            let seq = JOB_SEQ.fetch_add(1, Ordering::Relaxed);
            let staging_dir = std::env::temp_dir()
                .join("ligma-server-jobs")
                .join(format!("stage-{}-{seq}", std::process::id()));
            let unpack_res = if head.chunked {
                let chunked = ChunkedBodyReader::new(reader, MAX_JOB_BUNDLE_BYTES);
                bundle::unpack_job_bundle_from_reader(chunked, &staging_dir)
            } else if let Some(len) = head.content_length
                && len > 0
                && len <= MAX_JOB_BUNDLE_BYTES
            {
                let limited = reader.take(len);
                bundle::unpack_job_bundle_from_reader(limited, &staging_dir)
            } else {
                let _ = write_http_response(
                    &mut writer_stream,
                    "400 Bad Request",
                    "text/plain",
                    b"invalid or oversized Content-Length for job bundle",
                );
                return;
            };
            match unpack_res {
                Ok(spec) => {
                    let job_id =
                        coordinator.enqueue_remote(peer.ip().to_string(), staging_dir, spec);
                    let resp = serde_json::json!({ "job_id": job_id });
                    write_json_response(&mut writer_stream, "201 Created", &resp);
                }
                Err(e) => {
                    let _ = fs::remove_dir_all(&staging_dir);
                    let _ = write_http_response(
                        &mut writer_stream,
                        "400 Bad Request",
                        "text/plain",
                        format!("invalid job bundle: {e}").as_bytes(),
                    );
                }
            }
        }
        _ if path.starts_with("/api/v1/jobs/") => {
            let rest = &path["/api/v1/jobs/".len()..];
            if let Some(job_id) = rest.strip_suffix("/output")
                && head.method == "GET"
            {
                let Some(rel) = query_param(query, "path") else {
                    let _ = write_http_response(
                        &mut writer_stream,
                        "400 Bad Request",
                        "text/plain",
                        b"missing path query parameter",
                    );
                    return;
                };
                let Ok(safe_rel) = bundle::validate_bundle_rel_path(&rel) else {
                    let _ = write_http_response(
                        &mut writer_stream,
                        "400 Bad Request",
                        "text/plain",
                        b"unsafe output path",
                    );
                    return;
                };
                let Some(staging) = coordinator.get_remote_job_staging_dir(job_id) else {
                    let _ = write_http_response(
                        &mut writer_stream,
                        "404 Not Found",
                        "text/plain",
                        b"job not found",
                    );
                    return;
                };
                let file_path = staging.join(&safe_rel);
                match File::open(&file_path).and_then(|f| {
                    let len = f.metadata()?.len();
                    Ok((f, len))
                }) {
                    Ok((mut file, len)) => {
                        let _ = writer_stream.set_write_timeout(Some(Duration::from_secs(600)));
                        let header = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: {len}\r\nConnection: close\r\n\r\n"
                        );
                        if writer_stream.write_all(header.as_bytes()).is_ok() {
                            let _ = io::copy(&mut file, &mut writer_stream);
                            let _ = writer_stream.flush();
                        }
                    }
                    Err(_) => {
                        let _ = write_http_response(
                            &mut writer_stream,
                            "404 Not Found",
                            "text/plain",
                            b"output file not found",
                        );
                    }
                }
            } else if let Some(job_id) = rest.strip_suffix("/cancel")
                && head.method == "POST"
            {
                if coordinator.cancel_job(job_id) {
                    write_json_response(
                        &mut writer_stream,
                        "200 OK",
                        &serde_json::json!({ "cancelled": true }),
                    );
                } else {
                    let _ = write_http_response(
                        &mut writer_stream,
                        "404 Not Found",
                        "text/plain",
                        b"job not found",
                    );
                }
            } else if !rest.contains('/') && head.method == "GET" {
                if let Some(status) = coordinator.get_remote_job_status(rest) {
                    write_json_response(&mut writer_stream, "200 OK", &status);
                } else {
                    let _ = write_http_response(
                        &mut writer_stream,
                        "404 Not Found",
                        "text/plain",
                        b"job not found",
                    );
                }
            } else if !rest.contains('/') && head.method == "DELETE" {
                let cleaned = coordinator.cleanup_remote_job(rest);
                write_json_response(
                    &mut writer_stream,
                    "200 OK",
                    &serde_json::json!({ "cleaned": cleaned }),
                );
            } else {
                let _ = write_http_response(
                    &mut writer_stream,
                    "404 Not Found",
                    "text/plain",
                    b"endpoint not found",
                );
            }
        }
        _ => {
            let _ = write_http_response(
                &mut writer_stream,
                "404 Not Found",
                "text/plain",
                b"endpoint not found",
            );
        }
    }
}

// ---------------------------------------------------------------------------
// LAN Client: Discovery, Info Probe, and Remote Streaming Execution
// ---------------------------------------------------------------------------

fn short_http_agent(timeout_secs: u64) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(timeout_secs)))
        .max_idle_connections(0)
        .build()
        .into()
}

#[derive(Serialize, Deserialize)]
struct RemoteVisionDescribeRequest {
    vision_llm: crate::project::VisionLlmConfig,
    adapter: crate::project::ModelAdapter,
    ref_idx: usize,
    role_label: String,
    image_ext: String,
    image_b64: String,
}

#[derive(Serialize, Deserialize)]
struct RemoteVisionDescribeResponse {
    ok: bool,
    description: Option<String>,
    summary: Option<String>,
    details: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct RemoteExpandPromptRequest {
    local_llm: crate::project::LocalLlmConfig,
    item: crate::project::WorkItem,
}

#[derive(Serialize, Deserialize)]
struct RemoteExpandPromptResponse {
    ok: bool,
    prompt: Option<String>,
    negative_prompt: Option<String>,
    summary: Option<String>,
    details: Option<String>,
}

#[allow(clippy::too_many_arguments)]
pub fn remote_describe_reference(
    host: &str,
    port: u16,
    vision_llm: &crate::project::VisionLlmConfig,
    image_path: &Path,
    adapter: crate::project::ModelAdapter,
    ref_idx: usize,
    role_label: &str,
) -> Result<String, crate::prompt_expand::ExpansionFailure> {
    let bytes = fs::read(image_path).map_err(|e| crate::prompt_expand::ExpansionFailure {
        summary: format!("Failed to read reference image: {e}"),
        details: image_path.display().to_string(),
        exit_code: None,
    })?;
    let image_ext = image_path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("png")
        .to_owned();
    let req = RemoteVisionDescribeRequest {
        vision_llm: vision_llm.clone(),
        adapter,
        ref_idx,
        role_label: role_label.to_owned(),
        image_ext,
        image_b64: crate::prompt_expand::encode_base64(&bytes),
    };
    let req_json =
        serde_json::to_string(&req).map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Failed serializing remote vision request: {e}"),
            details: String::new(),
            exit_code: None,
        })?;
    let url = format!("http://{}:{port}/api/v1/vision-describe", host.trim());
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(
            vision_llm.request_timeout_secs.max(180) + 60,
        )))
        .build()
        .new_agent();
    let mut resp = agent
        .post(&url)
        .header("Content-Type", "application/json")
        .send(req_json)
        .map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Remote Vision LLM request failed: {e}"),
            details: format!("Target server: {url}"),
            exit_code: None,
        })?;
    let text =
        resp.body_mut()
            .read_to_string()
            .map_err(|e| crate::prompt_expand::ExpansionFailure {
                summary: format!("Failed reading remote Vision LLM response: {e}"),
                details: String::new(),
                exit_code: None,
            })?;
    let parsed: RemoteVisionDescribeResponse =
        serde_json::from_str(&text).map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Invalid JSON from remote Vision LLM: {e}"),
            details: text.clone(),
            exit_code: None,
        })?;
    if parsed.ok {
        parsed
            .description
            .ok_or_else(|| crate::prompt_expand::ExpansionFailure {
                summary: "Remote Vision LLM returned empty description".to_owned(),
                details: String::new(),
                exit_code: None,
            })
    } else {
        Err(crate::prompt_expand::ExpansionFailure {
            summary: parsed
                .summary
                .unwrap_or_else(|| "Remote Vision LLM failed".to_owned()),
            details: parsed.details.unwrap_or_default(),
            exit_code: None,
        })
    }
}

pub fn remote_expand_prompt(
    host: &str,
    port: u16,
    local_llm: &crate::project::LocalLlmConfig,
    item: &crate::project::WorkItem,
) -> Result<crate::prompt_expand::ExpandedPromptResult, crate::prompt_expand::ExpansionFailure> {
    let req = RemoteExpandPromptRequest {
        local_llm: local_llm.clone(),
        item: item.clone(),
    };
    let req_json =
        serde_json::to_string(&req).map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Failed serializing remote expand request: {e}"),
            details: String::new(),
            exit_code: None,
        })?;
    let url = format!("http://{}:{port}/api/v1/expand-prompt", host.trim());
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(
            local_llm.request_timeout_secs.max(180) + 60,
        )))
        .build()
        .new_agent();
    let mut resp = agent
        .post(&url)
        .header("Content-Type", "application/json")
        .send(req_json)
        .map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Remote Prompt Expansion request failed: {e}"),
            details: format!("Target server: {url}"),
            exit_code: None,
        })?;
    let text =
        resp.body_mut()
            .read_to_string()
            .map_err(|e| crate::prompt_expand::ExpansionFailure {
                summary: format!("Failed reading remote Prompt Expansion response: {e}"),
                details: String::new(),
                exit_code: None,
            })?;
    let parsed: RemoteExpandPromptResponse =
        serde_json::from_str(&text).map_err(|e| crate::prompt_expand::ExpansionFailure {
            summary: format!("Invalid JSON from remote Prompt Expansion: {e}"),
            details: text.clone(),
            exit_code: None,
        })?;
    if parsed.ok {
        Ok(crate::prompt_expand::ExpandedPromptResult {
            prompt: parsed.prompt.unwrap_or_default(),
            negative_prompt: parsed.negative_prompt,
        })
    } else {
        Err(crate::prompt_expand::ExpansionFailure {
            summary: parsed
                .summary
                .unwrap_or_else(|| "Remote Prompt Expansion failed".to_owned()),
            details: parsed.details.unwrap_or_default(),
            exit_code: None,
        })
    }
}

/// Fetches full `ServerInfo` (hardware, dependencies, cached models, queue) from a LAN server.
pub fn fetch_server_info(host: &str, port: u16) -> Result<ServerInfo, String> {
    let url = format!("http://{}:{}/api/v1/info", host.trim(), port);
    let agent = short_http_agent(8);
    let mut resp = agent
        .get(&url)
        .call()
        .map_err(|e| format!("Could not reach {host}:{port}: {e}"))?;
    let body = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("Failed reading server response: {e}"))?;
    serde_json::from_str::<ServerInfo>(&body)
        .map_err(|e| format!("Invalid server info JSON from {host}:{port}: {e}"))
}

/// Broadcasts UDP discovery packets on the LAN and probes responding `ligma` servers.
pub fn discover_lan_servers(discovery_port: u16) -> Vec<DiscoveredServer> {
    let Ok(sock) = UdpSocket::bind("0.0.0.0:0") else {
        return Vec::new();
    };
    let _ = sock.set_broadcast(true);
    let _ = sock.set_read_timeout(Some(Duration::from_millis(250)));

    let mut targets = vec![
        format!("255.255.255.255:{discovery_port}"),
        format!("127.0.0.1:{discovery_port}"),
    ];
    // Also send to subnet broadcast for each detected /24 LAN interface.
    for ip in detect_lan_ipv4_addresses() {
        let parts: Vec<&str> = ip.split('.').collect();
        if parts.len() == 4 {
            targets.push(format!(
                "{}.{}.{}.255:{discovery_port}",
                parts[0], parts[1], parts[2]
            ));
        }
    }

    for target in &targets {
        let _ = sock.send_to(DISCOVERY_MAGIC, target);
    }

    let deadline = std::time::Instant::now() + Duration::from_millis(1200);
    let mut by_id: HashMap<String, (String, DiscoveryBeacon)> = HashMap::new();
    let mut buf = [0u8; 2048];

    while std::time::Instant::now() < deadline {
        if let Ok((n, peer)) = sock.recv_from(&mut buf)
            && let Ok(beacon) = serde_json::from_slice::<DiscoveryBeacon>(&buf[..n])
        {
            let peer_ip = peer.ip().to_string();
            let replace = match by_id.get(&beacon.server_id) {
                None => true,
                // Prefer non-loopback LAN IP when both 127.0.0.1 and LAN reply.
                Some((existing_ip, _)) => existing_ip == "127.0.0.1" && peer_ip != "127.0.0.1",
            };
            if replace {
                by_id.insert(beacon.server_id.clone(), (peer_ip, beacon));
            }
        }
    }

    let mut out = Vec::with_capacity(by_id.len());
    for (_, (host, beacon)) in by_id {
        let port = beacon.port;
        let info = fetch_server_info(&host, port).ok();
        out.push(DiscoveredServer {
            host,
            port,
            beacon,
            info,
        });
    }
    out.sort_by(|a, b| a.beacon.server_name.cmp(&b.beacon.server_name));
    out
}

/// Parses user-entered `host` or `host:port` text into `(host, port)`.
pub fn parse_host_and_port(input: &str, default_port: u16) -> Result<(String, u16), String> {
    let trimmed = input
        .trim()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/');
    if trimmed.is_empty() {
        return Err("Enter a server hostname or IP address".to_owned());
    }
    if let Some((h, p)) = trimmed.rsplit_once(':')
        && !h.is_empty()
    {
        let port = p
            .parse::<u16>()
            .map_err(|_| format!("Invalid port `{p}`"))?;
        return Ok((h.to_owned(), port));
    }
    Ok((trimmed.to_owned(), default_port))
}

#[derive(Deserialize)]
struct SubmitJobResponse {
    job_id: String,
}

fn download_remote_output(
    host: &str,
    port: u16,
    job_id: &str,
    remote_rel_path: &str,
    local_dest_path: &Path,
) -> Result<u64, String> {
    let encoded = percent_encode_query(remote_rel_path);
    let url = format!("http://{host}:{port}/api/v1/jobs/{job_id}/output?path={encoded}");
    let agent = short_http_agent(600);
    if let Some(parent) = local_dest_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed creating local output dir: {e}"))?;
    }

    let mut last_err = String::new();
    for attempt in 1..=3usize {
        match agent.get(&url).call() {
            Ok(mut resp) => {
                let mut out = BufWriter::new(
                    File::create(local_dest_path)
                        .map_err(|e| format!("Failed creating local output file: {e}"))?,
                );
                let mut body_reader = resp.body_mut().as_reader();
                match io::copy(&mut body_reader, &mut out)
                    .and_then(|written| out.flush().map(|()| written))
                {
                    Ok(written) => return Ok(written),
                    Err(e) => {
                        last_err = format!("Failed streaming output `{remote_rel_path}`: {e}");
                    }
                }
            }
            Err(e) => {
                last_err = format!("Failed downloading `{remote_rel_path}` from server: {e}");
            }
        }
        if attempt < 3 {
            std::thread::sleep(Duration::from_secs(attempt as u64 * 2));
        }
    }
    Err(last_err)
}

/// Parameters for executing a planned project batch on a remote LAN `ligma` server.
pub struct RemoteQueueRequest<'a> {
    pub host: &'a str,
    pub port: u16,
    pub server_display_name: &'a str,
    pub project_root: &'a Path,
    pub project_name: &'a str,
    pub system: &'a SystemConfig,
    pub steps: &'a [PlannedStep],
}

/// Bundles a queued batch of work items, submits them to a connected LAN `ligma` server,
/// streams live progress/status/reports back to the client UI, downloads produced outputs
/// into retained local versioned paths under `project_root`, and cleans up remote temp files.
pub fn run_remote_queue_blocking<F>(
    req: &RemoteQueueRequest<'_>,
    cancel: &Arc<AtomicBool>,
    mut on_event: F,
) where
    F: FnMut(QueueRunEvent),
{
    let host = req.host;
    let port = req.port;
    let server_display_name = req.server_display_name;
    let project_root = req.project_root;
    let project_name = req.project_name;
    let system = req.system;
    let steps = req.steps;
    let fail_all = |summary: String, details: String, on_event: &mut F| {
        for step in steps {
            let report = ExecutionReport {
                work_item_id: step.item.id.clone(),
                work_item_name: step.item.name.clone(),
                stage: format!("Remote Server ({server_display_name})"),
                summary: summary.clone(),
                details: details.clone(),
                exit_code: None,
            };
            on_event(QueueRunEvent::ItemFailed {
                work_item_id: step.item.id.clone(),
                message: summary.clone(),
                report,
            });
        }
        on_event(QueueRunEvent::QueueFinished {
            completed: 0,
            failed: steps.len(),
        });
    };

    if let Some(first) = steps.first() {
        on_event(QueueRunEvent::ItemStatus {
            work_item_id: first.item.id.clone(),
            message: format!("Bundling inputs for {server_display_name}..."),
        });
    }

    let seq = JOB_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_bundle = std::env::temp_dir().join(format!(
        "ligma-client-job-{}-{seq}.ligma-bundle",
        std::process::id()
    ));

    let spec = JobBundleSpec {
        project_name: project_name.to_owned(),
        client_name: local_hostname(),
        system: system.clone(),
        steps: steps.to_vec(),
    };

    if let Err(err) = bundle::pack_job_bundle_to_file(project_root, &spec, &tmp_bundle) {
        let _ = fs::remove_file(&tmp_bundle);
        fail_all(
            "Failed to package work items into job bundle".to_owned(),
            err.to_string(),
            &mut on_event,
        );
        return;
    }

    if let Some(first) = steps.first() {
        on_event(QueueRunEvent::ItemStatus {
            work_item_id: first.item.id.clone(),
            message: format!("Uploading bundle to {server_display_name}..."),
        });
    }

    let upload_file = match File::open(&tmp_bundle) {
        Ok(f) => f,
        Err(err) => {
            let _ = fs::remove_file(&tmp_bundle);
            fail_all(
                "Failed to open temporary job bundle".to_owned(),
                err.to_string(),
                &mut on_event,
            );
            return;
        }
    };

    let submit_url = format!("http://{host}:{port}/api/v1/jobs");
    let submit_agent = short_http_agent(300);
    let submit_res = submit_agent
        .post(&submit_url)
        .header("Content-Type", "application/octet-stream")
        .send(upload_file);
    let _ = fs::remove_file(&tmp_bundle);

    let job_id = match submit_res {
        Ok(mut resp) => match resp
            .body_mut()
            .read_to_string()
            .ok()
            .and_then(|s| serde_json::from_str::<SubmitJobResponse>(&s).ok())
        {
            Some(parsed) => parsed.job_id,
            None => {
                fail_all(
                    format!("Invalid response submitting job to {server_display_name}"),
                    "Server returned unexpected response for POST /api/v1/jobs".to_owned(),
                    &mut on_event,
                );
                return;
            }
        },
        Err(err) => {
            fail_all(
                format!("Could not connect to server {server_display_name} ({host}:{port})"),
                err.to_string(),
                &mut on_event,
            );
            return;
        }
    };

    let poll_agent = short_http_agent(20);
    let status_url = format!("http://{host}:{port}/api/v1/jobs/{job_id}");
    let cancel_url = format!("http://{host}:{port}/api/v1/jobs/{job_id}/cancel");

    let mut last_states: BTreeMap<String, WorkItemRunState> = BTreeMap::new();
    let mut emitted_ref_descs: BTreeSet<(String, usize, String)> = BTreeSet::new();
    let mut emitted_expanded: BTreeSet<String> = BTreeSet::new();
    let mut emitted_failed: BTreeSet<String> = BTreeSet::new();
    let mut downloaded_outputs: BTreeSet<String> = BTreeSet::new();
    let mut cancel_sent = false;
    let mut completed_count = 0usize;
    let mut failed_count = 0usize;
    let mut poll_errors = 0usize;
    let mut disconnected_since: Option<std::time::Instant> = None;
    const MAX_DISCONNECT_DURATION: Duration = Duration::from_secs(600);

    loop {
        if cancel.load(Ordering::Relaxed) && !cancel_sent {
            let _ = poll_agent.post(&cancel_url).send_empty();
            cancel_sent = true;
        }

        let poll_res: Result<RemoteJobStatus, (bool, String)> = match poll_agent
            .get(&status_url)
            .call()
        {
            Ok(mut r) => match r.body_mut().read_to_string() {
                Ok(s) => serde_json::from_str::<RemoteJobStatus>(&s)
                    .map_err(|e| (false, format!("Invalid status JSON: {e}"))),
                Err(e) => Err((false, format!("Failed reading status body: {e}"))),
            },
            Err(ureq::Error::StatusCode(404)) => Err((
                true,
                format!(
                    "Job `{job_id}` no longer exists on {server_display_name} (server may have restarted)."
                ),
            )),
            Err(e) => Err((false, e.to_string())),
        };

        let status: RemoteJobStatus = match poll_res {
            Ok(st) => {
                poll_errors = 0;
                disconnected_since = None;
                st
            }
            Err((fatal, err_msg)) => {
                if fatal {
                    fail_all(
                        format!("Server {server_display_name} lost job `{job_id}`"),
                        err_msg,
                        &mut on_event,
                    );
                    return;
                }
                poll_errors += 1;
                let since = *disconnected_since.get_or_insert_with(std::time::Instant::now);
                let elapsed = since.elapsed();
                if cancel.load(Ordering::Relaxed) {
                    on_event(QueueRunEvent::QueueCancelled);
                    return;
                }
                if elapsed >= MAX_DISCONNECT_DURATION {
                    fail_all(
                        format!("Lost connection to server {server_display_name}"),
                        format!(
                            "Failed polling {status_url} for {}s ({poll_errors} attempts). Last error: {err_msg}",
                            elapsed.as_secs()
                        ),
                        &mut on_event,
                    );
                    return;
                }
                if (poll_errors == 1 || poll_errors.is_multiple_of(5))
                    && let Some(active_id) = steps
                        .iter()
                        .map(|s| s.item.id.as_str())
                        .find(|id| {
                            matches!(last_states.get(*id), Some(WorkItemRunState::Running { .. }))
                        })
                        .or_else(|| steps.first().map(|s| s.item.id.as_str()))
                {
                    on_event(QueueRunEvent::ItemStatus {
                        work_item_id: active_id.to_owned(),
                        message: format!(
                            "[{server_display_name}] Connection interrupted — reconnecting (attempt {poll_errors})..."
                        ),
                    });
                }
                // Exponential backoff capped at 5s, sleeping in short slices so cancel stays responsive.
                let backoff_ms = (500u64 << (poll_errors.saturating_sub(1).min(4))).min(5000);
                let deadline = std::time::Instant::now() + Duration::from_millis(backoff_ms);
                while std::time::Instant::now() < deadline {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(200));
                }
                continue;
            }
        };

        // Emit newly generated reference descriptions BEFORE expanded prompts so the client
        // updates input_descriptions first and computes a matching expansion_fingerprint.
        for r in &status.reference_descriptions {
            if emitted_ref_descs.insert((
                r.work_item_id.clone(),
                r.input_idx,
                r.description.clone(),
            )) {
                on_event(QueueRunEvent::ItemReferenceDescribed {
                    work_item_id: r.work_item_id.clone(),
                    input_idx: r.input_idx,
                    description: r.description.clone(),
                    source_hash: r.source_hash.clone(),
                });
            }
        }

        // Emit newly expanded prompts.
        for (id, (exp, exp_neg)) in &status.expanded_prompts {
            if emitted_expanded.insert(id.clone()) {
                on_event(QueueRunEvent::ItemPromptExpanded {
                    work_item_id: id.clone(),
                    expanded_prompt: exp.clone(),
                    expanded_negative_prompt: exp_neg.clone(),
                });
            }
        }

        // Emit state transitions & live step progress.
        for (id, st) in &status.item_states {
            if last_states.get(id) != Some(st) {
                last_states.insert(id.clone(), st.clone());
                if let WorkItemRunState::Running {
                    step,
                    total,
                    message,
                } = st
                {
                    if *total > 0 {
                        on_event(QueueRunEvent::ItemProgress {
                            work_item_id: id.clone(),
                            step: *step,
                            total: *total,
                            message: message.clone(),
                        });
                    } else {
                        on_event(QueueRunEvent::ItemStatus {
                            work_item_id: id.clone(),
                            message: format!("[{server_display_name}] {message}"),
                        });
                    }
                }
            }
        }

        // Emit failure reports.
        for (id, report) in &status.reports {
            if emitted_failed.insert(id.clone()) {
                failed_count += 1;
                on_event(QueueRunEvent::ItemFailed {
                    work_item_id: id.clone(),
                    message: report.summary.clone(),
                    report: report.clone(),
                });
            }
        }

        // Download any newly produced outputs into retained client paths.
        for out_meta in &status.outputs {
            let key = format!("{}::{}", out_meta.work_item_id, out_meta.rel_path);
            if !downloaded_outputs.insert(key) {
                continue;
            }
            on_event(QueueRunEvent::ItemStatus {
                work_item_id: out_meta.work_item_id.clone(),
                message: format!("Downloading output from {server_display_name}..."),
            });
            let local_rel =
                project::allocate_retained_output_path(project_root, &out_meta.rel_path);
            let local_abs = project_root.join(&local_rel);
            match download_remote_output(host, port, &job_id, &out_meta.rel_path, &local_abs) {
                Ok(written_bytes) => {
                    let mut produced_item = out_meta.produced_item.clone();
                    produced_item.output_path = local_rel.clone();
                    completed_count += 1;
                    on_event(QueueRunEvent::ItemDone {
                        work_item_id: out_meta.work_item_id.clone(),
                        output_path: local_rel,
                        size_bytes: written_bytes,
                        skipped: out_meta.skipped,
                        elapsed_ms: out_meta.elapsed_ms,
                        produced_item: Box::new(produced_item),
                        upstream_items: out_meta.upstream_items.clone(),
                    });
                }
                Err(err) => {
                    failed_count += 1;
                    let report = ExecutionReport {
                        work_item_id: out_meta.work_item_id.clone(),
                        work_item_name: out_meta.produced_item.name.clone(),
                        stage: format!("Output Download ({server_display_name})"),
                        summary: "Failed to download generated output from server".to_owned(),
                        details: err.clone(),
                        exit_code: None,
                    };
                    on_event(QueueRunEvent::ItemFailed {
                        work_item_id: out_meta.work_item_id.clone(),
                        message: err,
                        report,
                    });
                }
            }
        }

        if !status.summary.phase.is_active() {
            let _ = poll_agent.delete(&status_url).call();
            if status.summary.phase == JobPhase::Cancelled || cancel_sent {
                on_event(QueueRunEvent::QueueCancelled);
            } else {
                on_event(QueueRunEvent::QueueFinished {
                    completed: completed_count,
                    failed: failed_count,
                });
            }
            return;
        }

        std::thread::sleep(Duration::from_millis(750));
    }
}

// ---------------------------------------------------------------------------
// Integration Tests (Loopback LAN Server <-> Client End-to-End)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardware::GpuBackend;
    use crate::project::{InputRole, ModelAdapter, Project, WorkInput, WorkItem};
    use crate::queue::plan_execution;

    static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(label: &str) -> PathBuf {
        let n = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("ligma-net-test-{label}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parse_host_and_port_handles_schemes_and_defaults() {
        assert_eq!(
            parse_host_and_port("192.168.1.50", 47820).unwrap(),
            ("192.168.1.50".to_owned(), 47820)
        );
        assert_eq!(
            parse_host_and_port("http://desktop.local:49000/", 47820).unwrap(),
            ("desktop.local".to_owned(), 49000)
        );
        assert!(parse_host_and_port("", 47820).is_err());
        assert!(parse_host_and_port("host:notaport", 47820).is_err());
    }

    #[test]
    fn loopback_server_executes_remote_mock_job_bundle_and_streams_outputs() {
        let client_dir = temp_dir("client-proj");
        let mut handle = Project::create(&client_dir, "Remote Chain".to_owned()).unwrap();
        fs::write(handle.root.join("assets/ref.png"), b"REF-PNG-PAYLOAD").unwrap();

        let mut wi1 = WorkItem::new_image("img-1", "Base Shot");
        wi1.adapter = ModelAdapter::Mock;
        wi1.model_id = "mock/image".to_owned();
        wi1.inputs.push(WorkInput::AssetFile {
            path: "assets/ref.png".to_owned(),
            role: InputRole::Reference,
        });

        let mut wi2 = WorkItem::new_image("img-2", "Refined Shot");
        wi2.adapter = ModelAdapter::Mock;
        wi2.model_id = "mock/image".to_owned();
        wi2.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "img-1".to_owned(),
            role: InputRole::Reference,
        });

        handle.project.work_items = vec![wi1, wi2];
        handle.project.save(&handle.root).unwrap();

        // Start a real LAN server on an ephemeral OS-assigned port.
        let node = Arc::new(RwLock::new(LocalNodeSnapshot {
            server_id: "srv-test-gpu".to_owned(),
            server_name: "Desktop RTX".to_owned(),
            hostname: "desktop-gpu".to_owned(),
            port: 0,
            hardware: HardwareProfile {
                backend: GpuBackend::Cuda,
                gpu_name: Some("NVIDIA GeForce RTX 3080 Ti".to_owned()),
                vram_mb: 12_288,
                system_ram_mb: 65_536,
                compute_cap: Some((8, 6)),
                supports_bf16: true,
                supports_fp8: false,
                unified_memory: false,
                tier: HardwareTier::MidVram,
            },
            deps: DependencyReport {
                checked: true,
                venv_exists: true,
                python_bin_used: ".venv/bin/python".to_owned(),
                items: Vec::new(),
            },
            cached_models: Vec::new(),
            hf_token: None,
            hf_home: None,
        }));
        let coordinator = JobCoordinator::new(Arc::clone(&node));
        let mut server = LanServerHandle::start(0, 0, Arc::clone(&node), Arc::clone(&coordinator))
            .expect("start ephemeral LAN server");

        // Verify /api/v1/info reports the server's RTX 3080 Ti hardware profile.
        let info = fetch_server_info("127.0.0.1", server.port).expect("fetch server info");
        assert_eq!(info.server_id, "srv-test-gpu");
        assert_eq!(
            info.hardware.gpu_name.as_deref(),
            Some("NVIDIA GeForce RTX 3080 Ti")
        );
        assert_eq!(info.hardware.tier, HardwareTier::MidVram);

        // Execute chained mock work items remotely from client -> server -> client outputs.
        let steps =
            plan_execution(&handle.project.work_items, &["img-2".to_owned()], true).unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut done_paths = Vec::new();
        let mut finished = None;

        run_remote_queue_blocking(
            &RemoteQueueRequest {
                host: "127.0.0.1",
                port: server.port,
                server_display_name: "Desktop RTX",
                project_root: &handle.root,
                project_name: &handle.project.name,
                system: &handle.project.system,
                steps: &steps,
            },
            &cancel,
            |ev| match ev {
                QueueRunEvent::ItemDone { output_path, .. } => done_paths.push(output_path),
                QueueRunEvent::QueueFinished { completed, failed } => {
                    finished = Some((completed, failed));
                }
                _ => {}
            },
        );

        assert_eq!(finished, Some((2, 0)));
        assert_eq!(done_paths.len(), 2);
        for rel in &done_paths {
            let p = handle.root.join(rel);
            assert!(p.is_file(), "expected downloaded output at {}", p.display());
            assert!(fs::metadata(&p).unwrap().len() > 0);
        }

        // Verify the server's shared queue recorded the remote client job!
        let server_queue = coordinator.snapshot_queue();
        assert_eq!(server_queue.len(), 1);
        assert!(server_queue[0].owner.is_remote());
        assert_eq!(server_queue[0].phase, JobPhase::Completed);
        assert_eq!(server_queue[0].completed_items, 2);

        server.stop();
        let _ = fs::remove_dir_all(&client_dir);
    }
}
