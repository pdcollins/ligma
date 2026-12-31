//! Managed Python worker bridge over JSONL stdio (`worker/main.py`) with Phase 1
//! `llama-server` prompt expansion, piped stderr capture, orphan-safe RAII process cleanup,
//! automatic crash recovery, and DAG-aware continue-on-failure.
//!
//! Always invoke `run_queue_blocking` off the Rune UI thread (`rune::task::spawn`).

use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::hf::cache::resolve_hf_hub_dir;
use crate::project::{self, ProvenanceBlob, SystemConfig, WorkInput, WorkItem};
use crate::prompt_expand::{self, ExpansionEvent, VisionDescribeEvent};
use crate::queue::{PlannedStep, ResolvedInput};
use crate::workspace::ExecutionReport;

/// Shared cancellation handle supporting both whole-batch cancellation and targeted
/// per-item kill/skip inside an active batch.
#[derive(Clone, Debug, Default)]
pub struct QueueCancelControl {
    cancel_all: Arc<AtomicBool>,
    cancelled_items: Arc<Mutex<HashSet<String>>>,
}

impl QueueCancelControl {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_flag(cancel_all: Arc<AtomicBool>) -> Self {
        Self {
            cancel_all,
            cancelled_items: Arc::new(Mutex::new(HashSet::new())),
        }
    }

    pub fn flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel_all)
    }

    pub fn cancel_all(&self) {
        self.cancel_all.store(true, Ordering::Relaxed);
    }

    pub fn is_all_cancelled(&self) -> bool {
        self.cancel_all.load(Ordering::Relaxed)
    }

    pub fn cancel_item(&self, item_id: &str) {
        if let Ok(mut guard) = self.cancelled_items.lock() {
            guard.insert(item_id.to_owned());
        }
    }

    pub fn is_item_cancelled(&self, item_id: &str) -> bool {
        self.cancelled_items
            .lock()
            .map(|guard| guard.contains(item_id))
            .unwrap_or(false)
    }
}

/// Raises a child process's Linux `oom_score_adj` (unprivileged when raising above the parent's
/// score) so if the kernel OOM killer fires, it always sacrifices only the heavy Python/LLM
/// worker subprocess rather than terminating the parent `ligma` desktop application.
pub(crate) fn raise_child_oom_score_adj(pid: u32, score: i32) {
    #[cfg(target_os = "linux")]
    {
        let clamped = score.clamp(0, 1000);
        let _ = std::fs::write(format!("/proc/{pid}/oom_score_adj"), format!("{clamped}\n"));
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (pid, score);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct HostRamSample {
    total_mb: u64,
    available_mb: u64,
    worker_rss_mb: u64,
    /// macOS `kern.memorystatus_vm_pressure_level`: 1 = Normal, 2 = Warn, 4 = Critical.
    macos_pressure_level: Option<u32>,
    /// Swap currently in use (MiB), e.g. from macOS `sysctl -n vm.swapusage`.
    swap_used_mb: Option<u64>,
    /// Memory occupied by the macOS VM compressor (MiB), from `vm_stat`.
    compressed_mb: Option<u64>,
}

/// Parses `MemTotal` and `MemAvailable` (in MiB) from Linux `/proc/meminfo` contents.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_proc_meminfo_mb(contents: &str) -> Option<(u64, u64)> {
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest.split_whitespace().next()?.parse::<u64>().ok();
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest.split_whitespace().next()?.parse::<u64>().ok();
        }
        if total_kb.is_some() && avail_kb.is_some() {
            break;
        }
    }
    Some((total_kb? / 1024, avail_kb? / 1024))
}

/// Parses `VmRSS` (in MiB) from Linux `/proc/<pid>/status` contents.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
fn parse_proc_status_rss_mb(contents: &str) -> Option<u64> {
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kb / 1024);
        }
    }
    None
}

/// Parses `used = <val><unit>` (in MiB) from macOS `sysctl -n vm.swapusage` output
/// (e.g. `total = 1024.00M  used = 512.50M  free = 511.50M  (encrypted)`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn parse_macos_swapusage_used_mb(stdout: &str) -> Option<u64> {
    let idx = stdout.find("used")?;
    let after = stdout[idx + 4..].trim_start();
    let after_eq = after.strip_prefix('=')?.trim_start();
    let token = after_eq.split_whitespace().next()?;
    let (num_str, mult) =
        if let Some(s) = token.strip_suffix('G').or_else(|| token.strip_suffix('g')) {
            (s, 1024.0_f64)
        } else if let Some(s) = token.strip_suffix('M').or_else(|| token.strip_suffix('m')) {
            (s, 1.0_f64)
        } else if let Some(s) = token.strip_suffix('K').or_else(|| token.strip_suffix('k')) {
            (s, 1.0_f64 / 1024.0_f64)
        } else {
            (token, 1.0_f64)
        };
    let val = num_str.parse::<f64>().ok()?;
    if !val.is_finite() || val < 0.0 {
        return None;
    }
    Some((val * mult).round() as u64)
}

/// Parses macOS `sysctl -n kern.memorystatus_vm_pressure_level` (`1`=Normal, `2`=Warn, `4`=Critical).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn parse_macos_pressure_level(stdout: &str) -> Option<u32> {
    stdout.trim().parse::<u32>().ok()
}

/// Parses macOS `ps -o rss= -p <pid>` output (KiB) into MiB.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn parse_macos_ps_rss_mb(stdout: &str) -> Option<u64> {
    let kb = stdout.trim().parse::<u64>().ok()?;
    Some(kb / 1024)
}

/// Parses macOS `vm_stat` output into `(available_mb, compressed_mb)` given `total_mb`.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn parse_macos_vm_stat_watchdog(stdout: &str, total_mb: u64) -> Option<(u64, u64)> {
    let mut page_size = 16_384u64;
    let mut active = 0u64;
    let mut wired = 0u64;
    let mut compressed = 0u64;
    let mut saw_any = false;
    for line in stdout.lines() {
        if let Some(pos) = line.find("page size of ") {
            let rest = &line[pos + 13..];
            if let Some(n) = rest.split_whitespace().next().and_then(|v| v.parse().ok()) {
                page_size = n;
            }
        } else if line.starts_with("Pages active:") {
            active = line
                .split(':')
                .nth(1)
                .and_then(|v| v.trim().trim_end_matches('.').parse().ok())
                .unwrap_or(0);
            saw_any = true;
        } else if line.starts_with("Pages wired down:") {
            wired = line
                .split(':')
                .nth(1)
                .and_then(|v| v.trim().trim_end_matches('.').parse().ok())
                .unwrap_or(0);
            saw_any = true;
        } else if line.starts_with("Pages occupied by compressor:") {
            compressed = line
                .split(':')
                .nth(1)
                .and_then(|v| v.trim().trim_end_matches('.').parse().ok())
                .unwrap_or(0);
            saw_any = true;
        }
    }
    if !saw_any {
        return None;
    }
    let used_mb = active
        .saturating_add(wired)
        .saturating_add(compressed)
        .saturating_mul(page_size)
        / (1024 * 1024);
    let compressed_mb = compressed.saturating_mul(page_size) / (1024 * 1024);
    Some((total_mb.saturating_sub(used_mb), compressed_mb))
}

/// Returns true when the host is in an acute emergency state (e.g. macOS kernel Critical VM
/// pressure or runaway swap > 32 GiB) that requires immediate worker termination before the
/// kernel VM compressor locks up and triggers a `watchdogd` kernel panic.
fn is_ram_emergency_abort(sample: HostRamSample) -> bool {
    if sample.total_mb == 0 || sample.worker_rss_mb < 256 {
        return false;
    }
    if sample.macos_pressure_level.is_some_and(|lvl| lvl >= 4) {
        return true;
    }
    if sample.swap_used_mb.is_some_and(|swap| swap >= 32_768) {
        return true;
    }
    false
}

/// Returns true when host available RAM has dropped below a critical safety floor (4% of total
/// RAM, clamped to `[768 MiB, 2048 MiB]`) while the worker holds significant RSS, OR when macOS
/// memory pressure / swap / VM compressor usage indicates imminent swap-thrash deadlock.
fn is_ram_critically_low(sample: HostRamSample) -> bool {
    if sample.total_mb == 0 {
        return false;
    }
    if is_ram_emergency_abort(sample) {
        return true;
    }
    let is_macos_sample = sample.macos_pressure_level.is_some()
        || sample.swap_used_mb.is_some()
        || sample.compressed_mb.is_some();
    // On macOS, Metal GPU allocations are tracked in `phys_footprint` rather than full POSIX RSS,
    // so a worker using 60+ GiB of Metal memory may report a lower `ps -o rss=` value.
    let min_worker_rss_mb = if is_macos_sample { 256 } else { 1024 };
    if sample.worker_rss_mb < min_worker_rss_mb {
        return false;
    }
    if let Some(swap_mb) = sample.swap_used_mb {
        let swap_warn_limit = (sample.total_mb / 4).clamp(12_288, 24_576);
        let under_pressure = sample.macos_pressure_level.is_some_and(|lvl| lvl >= 2)
            || sample
                .compressed_mb
                .is_some_and(|comp| comp >= sample.total_mb / 4)
            || sample.available_mb < (sample.total_mb / 8).clamp(2048, 8192);
        if swap_mb >= swap_warn_limit && under_pressure {
            return true;
        }
    }
    if let Some(comp_mb) = sample.compressed_mb
        && comp_mb >= sample.total_mb / 2
    {
        return true;
    }
    let floor_mb = (sample.total_mb / 25).clamp(768, 2048);
    sample.available_mb < floor_mb
}

fn sample_host_and_worker_ram(worker_pid: u32) -> Option<HostRamSample> {
    #[cfg(target_os = "linux")]
    {
        let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
        let (total_mb, available_mb) = parse_proc_meminfo_mb(&meminfo)?;
        let status = std::fs::read_to_string(format!("/proc/{worker_pid}/status")).ok()?;
        let worker_rss_mb = parse_proc_status_rss_mb(&status)?;
        Some(HostRamSample {
            total_mb,
            available_mb,
            worker_rss_mb,
            macos_pressure_level: None,
            swap_used_mb: None,
            compressed_mb: None,
        })
    }
    #[cfg(target_os = "macos")]
    {
        static MACOS_TOTAL_RAM_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        let total_mb = *MACOS_TOTAL_RAM_MB.get_or_init(|| {
            Command::new("sysctl")
                .args(["-n", "hw.memsize"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| {
                    String::from_utf8_lossy(&o.stdout)
                        .trim()
                        .parse::<u64>()
                        .ok()
                })
                .map(|b| b / (1024 * 1024))
                .unwrap_or(0)
        });
        if total_mb == 0 {
            return None;
        }
        let pid_str = worker_pid.to_string();
        let ps_out = Command::new("ps")
            .args(["-o", "rss=", "-p", &pid_str])
            .output()
            .ok()?;
        if !ps_out.status.success() {
            return None;
        }
        let worker_rss_mb = parse_macos_ps_rss_mb(&String::from_utf8_lossy(&ps_out.stdout))?;

        let sysctl_out = Command::new("sysctl")
            .args(["-n", "kern.memorystatus_vm_pressure_level", "vm.swapusage"])
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
        let mut macos_pressure_level = None;
        let mut swap_used_mb = None;
        if let Some(raw) = sysctl_out {
            let mut lines = raw.lines();
            if let Some(l1) = lines.next() {
                macos_pressure_level = parse_macos_pressure_level(l1);
            }
            if let Some(l2) = lines.next() {
                swap_used_mb = parse_macos_swapusage_used_mb(l2);
            }
        }

        let vm_out = Command::new("vm_stat")
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).into_owned());
        let (available_mb, compressed_mb) = vm_out
            .as_deref()
            .and_then(|raw| parse_macos_vm_stat_watchdog(raw, total_mb))
            .map(|(avail, comp)| (avail, Some(comp)))
            .unwrap_or((total_mb, None));

        Some(HostRamSample {
            total_mb,
            available_mb,
            worker_rss_mb,
            macos_pressure_level,
            swap_used_mb,
            compressed_mb,
        })
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        let _ = worker_pid;
        None
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum QueueRunEvent {
    /// Emitted by LAN clients as soon as `POST /api/v1/jobs` succeeds and returns the
    /// server-assigned `job_id`, so the UI can bind its local `runner_id` to `server_job_id`
    /// and never double-attach on project switch or server reconnect.
    RemoteJobAssigned {
        server_job_id: String,
    },
    /// Emitted by LAN clients once a submitted batch is accepted by the server and queued
    /// behind earlier active jobs (so temporary upload status transitions cleanly to `Queued`).
    BatchQueued {
        message: String,
    },
    /// Emitted when an item returns from a pre-pass phase (Vision I2T / Local LLM prompt
    /// expansion) back to waiting in the queue for diffusion execution, or when a remote poll
    /// observes a `Running -> Queued` state transition.
    ItemQueued {
        work_item_id: String,
    },
    ItemStarted {
        work_item_id: String,
    },
    ItemStatus {
        work_item_id: String,
        message: String,
    },
    ItemReferenceDescribed {
        work_item_id: String,
        input_idx: usize,
        description: String,
        source_hash: Option<String>,
    },
    ItemPromptExpanded {
        work_item_id: String,
        expanded_prompt: String,
        expanded_negative_prompt: Option<String>,
    },
    ItemAudioPromptExpanded {
        work_item_id: String,
        expanded_prompt: String,
        expanded_negative_prompt: Option<String>,
    },
    ItemProgress {
        work_item_id: String,
        step: u32,
        total: u32,
        message: String,
    },
    ItemDone {
        work_item_id: String,
        output_path: String,
        size_bytes: u64,
        skipped: bool,
        elapsed_ms: u64,
        produced_item: Box<WorkItem>,
        upstream_items: Vec<WorkItem>,
        provenance_blobs: Vec<ProvenanceBlob>,
    },
    ItemFailed {
        work_item_id: String,
        message: String,
        report: ExecutionReport,
    },
    ItemCancelled {
        work_item_id: String,
        message: String,
    },
    QueueFinished {
        completed: usize,
        failed: usize,
    },
    QueueCancelled,
}

#[derive(Serialize)]
struct RunItemCommand<'a> {
    id: u64,
    op: &'static str,
    project_root: String,
    system: &'a SystemConfig,
    item: &'a crate::project::WorkItem,
    resolved_inputs: &'a [ResolvedInput],
    audio_resolved_inputs: &'a [ResolvedInput],
}

/// Resolves the Python executable path from `SystemConfig`, falling back to the local `.venv`
/// interpreter (`.venv/Scripts/python.exe` on Windows, `.venv/bin/python` on Unix) and then
/// system `python` / `python3`.
pub fn resolve_python_bin(configured: &str) -> String {
    let trimmed = configured.trim();
    if !trimmed.is_empty() {
        let p = Path::new(trimmed);
        if p.is_file() || (!trimmed.contains('/') && !trimmed.contains('\\')) {
            return trimmed.to_owned();
        }
    }
    if let Some(venv_py) = crate::deps::find_venv_python() {
        return venv_py.to_string_lossy().into_owned();
    }
    #[cfg(target_os = "windows")]
    {
        "python".to_owned()
    }
    #[cfg(not(target_os = "windows"))]
    {
        "python3".to_owned()
    }
}

/// Resolves the path to `worker/main.py` relative to the workspace, packaged bundle
/// (including macOS `.app/Contents/Resources/worker/`), or binary location.
pub fn resolve_worker_script() -> Result<PathBuf, String> {
    let local = PathBuf::from("worker").join("main.py");
    if local.is_file() {
        return Ok(local);
    }
    if let Ok(exe) = std::env::current_exe() {
        for ancestor in exe.ancestors().skip(1).take(4) {
            let candidate = ancestor.join("worker").join("main.py");
            if candidate.is_file() {
                return Ok(candidate);
            }
            let resources = ancestor.join("Resources").join("worker").join("main.py");
            if resources.is_file() {
                return Ok(resources);
            }
        }
    }
    Err("could not locate worker/main.py".to_owned())
}

/// Drains a worker stderr byte stream, capturing LF (`\n`) and Windows CRLF (`\r\n`) lines into
/// `buf` while treating standalone CR (`\r`, e.g. tqdm progress overwrites) as live status-only
/// updates so crash logs on Windows are never lost.
#[derive(Default)]
struct StderrRing {
    total: usize,
    lines: Vec<String>,
}

impl StderrRing {
    fn push(&mut self, line: String) {
        self.total = self.total.saturating_add(1);
        self.lines.push(line);
        if self.lines.len() > 250 {
            let drain = self.lines.len() - 250;
            self.lines.drain(0..drain);
        }
    }
}

fn drain_worker_stderr(
    mut reader: impl std::io::Read,
    buf: &Arc<Mutex<StderrRing>>,
    status_tx: &std::sync::mpsc::Sender<String>,
) {
    let mut pending = Vec::<u8>::with_capacity(256);
    let mut chunk = [0u8; 512];
    let mut saw_cr = false;

    let flush_segment = |bytes: &[u8], is_newline: bool| {
        let text = String::from_utf8_lossy(bytes);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return;
        }
        if let Some(pretty) = parse_worker_stderr_progress(trimmed) {
            let _ = status_tx.send(pretty);
        }
        if is_newline && let Ok(mut guard) = buf.lock() {
            guard.push(trimmed.to_owned());
        }
    };

    loop {
        match reader.read(&mut chunk) {
            Ok(0) => {
                if !pending.is_empty() {
                    flush_segment(&pending, true);
                    pending.clear();
                }
                break;
            }
            Ok(n) => {
                for &b in &chunk[..n] {
                    if saw_cr {
                        saw_cr = false;
                        if b == b'\n' {
                            // Windows CRLF (`\r\n`) is a real line terminator.
                            flush_segment(&pending, true);
                            pending.clear();
                            continue;
                        }
                        // Standalone CR (`\r`) without LF: tqdm carriage-return overwrite.
                        flush_segment(&pending, false);
                        pending.clear();
                    }
                    if b == b'\r' {
                        saw_cr = true;
                    } else if b == b'\n' {
                        flush_segment(&pending, true);
                        pending.clear();
                    } else {
                        pending.push(b);
                        if pending.len() > 4096 {
                            flush_segment(&pending, true);
                            pending.clear();
                        }
                    }
                }
            }
            Err(_) => break,
        }
    }
}

/// RAII wrapper around the Python worker child process. Guarantees stdout/stderr are continuously
/// drained (never deadlocking on full pipes or blocking cancellation) and the child is killed
/// and reaped on Drop.
struct ManagedWorker {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    stdout_rx: std::sync::mpsc::Receiver<String>,
    stderr_status_rx: std::sync::mpsc::Receiver<String>,
    stderr_log: Arc<Mutex<StderrRing>>,
    stderr_done: Arc<AtomicBool>,
}

impl ManagedWorker {
    fn spawn(
        python_bin: &str,
        script: &Path,
        system: &SystemConfig,
        hf_token: Option<&str>,
        hf_home: Option<&Path>,
    ) -> Result<Self, String> {
        let mut cmd = Command::new(python_bin);
        crate::deps::configure_background_command(&mut cmd);
        cmd.arg("-u")
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        if !system.cuda_alloc_conf.trim().is_empty() {
            cmd.env("PYTORCH_CUDA_ALLOC_CONF", system.cuda_alloc_conf.trim());
        }
        if (cfg!(target_os = "macos")
            || matches!(
                system.device,
                project::DeviceMode::Mps | project::DeviceMode::Mlx
            ))
            && std::env::var_os("PYTORCH_ENABLE_MPS_FALLBACK").is_none()
        {
            cmd.env("PYTORCH_ENABLE_MPS_FALLBACK", "1");
        }
        if let Some(tok) = hf_token {
            cmd.env("HF_TOKEN", tok);
        }
        if let Some(home) = hf_home {
            cmd.env("HF_HOME", home);
        }

        let mut child = cmd
            .spawn()
            .map_err(|err| format!("failed to spawn `{python_bin}`: {err}"))?;
        raise_child_oom_score_adj(child.id(), 500);

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "failed to open worker stdin pipe".to_owned())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "failed to open worker stdout pipe".to_owned())?;

        let stderr_log = Arc::new(Mutex::new(StderrRing::default()));
        let stderr_done = Arc::new(AtomicBool::new(false));
        let (stderr_status_tx, stderr_status_rx) = std::sync::mpsc::channel::<String>();
        if let Some(stderr) = child.stderr.take() {
            let buf = Arc::clone(&stderr_log);
            let done = Arc::clone(&stderr_done);
            std::thread::spawn(move || {
                drain_worker_stderr(BufReader::new(stderr), &buf, &stderr_status_tx);
                done.store(true, Ordering::Release);
            });
        } else {
            stderr_done.store(true, Ordering::Release);
        }

        let (stdout_tx, stdout_rx) = std::sync::mpsc::channel::<String>();
        std::thread::spawn(move || {
            let reader = BufReader::new(stdout);
            for line in reader.lines().map_while(Result::ok) {
                if stdout_tx.send(line).is_err() {
                    break;
                }
            }
        });

        Ok(Self {
            child: Some(child),
            stdin: Some(stdin),
            stdout_rx,
            stderr_status_rx,
            stderr_log,
            stderr_done,
        })
    }

    fn pid(&self) -> Option<u32> {
        self.child.as_ref().map(Child::id)
    }

    fn wait_for_stderr_drain(&self, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        while !self.stderr_done.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
    }

    fn kill_now(&mut self) {
        self.stdin.take();
        let Some(mut child) = self.child.take() else {
            return;
        };
        let _ = child.kill();
        // Wait briefly for immediate reaping; if macOS Metal/GPU drivers take longer to
        // drain an in-flight command buffer after SIGKILL, finish reaping on a detached
        // background thread so UI cancellation never freezes on "Cancelling...".
        let deadline = Instant::now() + Duration::from_millis(250);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        let _ = std::thread::Builder::new()
            .name("ligma-worker-reap".to_owned())
            .spawn(move || {
                let _ = child.wait();
            });
    }

    fn stderr_mark(&self) -> usize {
        self.stderr_log.lock().map(|g| g.total).unwrap_or(0)
    }

    fn stderr_since(&self, mark: usize) -> String {
        let Ok(guard) = self.stderr_log.lock() else {
            return String::new();
        };
        let new_count = guard.total.saturating_sub(mark);
        let take = new_count.min(guard.lines.len());
        if take == 0 {
            let tail_start = guard.lines.len().saturating_sub(40);
            guard.lines[tail_start..].join("\n")
        } else {
            let start = guard.lines.len() - take;
            guard.lines[start..].join("\n")
        }
    }

    fn shutdown_gracefully(&mut self) {
        if self.child.is_none() {
            return;
        }
        if let Some(mut stdin) = self.stdin.take() {
            let _ = writeln!(stdin, r#"{{"id":0,"op":"shutdown"}}"#);
            let _ = stdin.flush();
            drop(stdin);
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            if let Some(child) = self.child.as_mut()
                && let Ok(Some(_)) = child.try_wait()
            {
                self.child = None;
                return;
            }
            std::thread::sleep(Duration::from_millis(40));
        }
        self.kill_now();
    }

    fn exit_code(&mut self) -> Option<i32> {
        let child = self.child.as_mut()?;
        let status = match child.try_wait() {
            Ok(Some(s)) => {
                self.child = None;
                s
            }
            Ok(None) => {
                // Bound wait so a child that closed pipes without exiting never freezes the coordinator.
                let deadline = Instant::now() + Duration::from_secs(2);
                loop {
                    match child.try_wait() {
                        Ok(Some(s)) => {
                            self.child = None;
                            break s;
                        }
                        Ok(None) if Instant::now() < deadline => {
                            std::thread::sleep(Duration::from_millis(25));
                        }
                        _ => {
                            self.kill_now();
                            return None;
                        }
                    }
                }
            }
            Err(_) => return None,
        };
        if let Some(code) = status.code() {
            return Some(code);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::ExitStatusExt;
            if let Some(sig) = status.signal() {
                return Some(128 + sig);
            }
        }
        None
    }
}

impl Drop for ManagedWorker {
    fn drop(&mut self) {
        self.shutdown_gracefully();
    }
}

/// Executes `steps` in three VRAM-safe phases (plus automatic post-video audio muxing):
/// 0. **Vision I2T phase** (`vision_llm.auto_generate_on_queue`): starts `llama-server --mmproj`,
///    generates target-model-tailored descriptions for uncached image references, then shuts down.
/// 1. **Prompt expansion phase** (`expand_prompt` / `audio.expand_prompt`): starts `llama-server`,
///    expands primary and audio prompts using packaged guides, emits `ItemPromptExpanded` /
///    `ItemAudioPromptExpanded`, then shuts `llama-server` down completely to free GPU VRAM.
/// 2. **Generation phase**: runs each runnable step inside a managed Python worker process,
///    streaming JSONL progress/status/done/error events (and running post-video `run_audio` +
///    FFmpeg muxing when `item.audio.enabled` is true). If an item fails or the Python worker
///    crashes, records a detailed `ExecutionReport`, skips only downstream dependents of failed
///    items, automatically respawns a fresh worker if needed, and continues independent items.
#[cfg(test)]
pub fn run_queue_blocking<F>(
    project_root: &Path,
    system: &SystemConfig,
    steps: &[PlannedStep],
    hf_token: Option<&str>,
    hf_home: Option<&Path>,
    cancel: &Arc<AtomicBool>,
    on_event: F,
) where
    F: FnMut(QueueRunEvent),
{
    let control = QueueCancelControl::from_flag(Arc::clone(cancel));
    run_queue_blocking_with_control(
        project_root,
        system,
        steps,
        hf_token,
        hf_home,
        &control,
        on_event,
    );
}

pub fn run_queue_blocking_with_control<F>(
    project_root: &Path,
    system: &SystemConfig,
    steps: &[PlannedStep],
    hf_token: Option<&str>,
    hf_home: Option<&Path>,
    control: &QueueCancelControl,
    mut on_event: F,
) where
    F: FnMut(QueueRunEvent),
{
    let cancel = &control.flag();
    let mut working_steps: Vec<PlannedStep> = steps.to_vec();
    for step in &mut working_steps {
        // Preserve persisted `adapter` (including `detected_adapter` from `model_index.json`
        // for custom-named fine-tunes) whenever it is valid for `step.item.kind`.
        if !step.item.adapter.is_valid_for_kind(step.item.kind) {
            step.item.adapter =
                crate::project::ModelAdapter::infer_for_model(step.item.kind, &step.item.model_id);
        }
        if step.item.audio.enabled {
            step.item.audio.adapter = step.item.audio.effective_adapter();
        }
    }
    let mut failed_ids: HashSet<String> = HashSet::new();
    let mut cancelled_ids: HashSet<String> = HashSet::new();
    let mut completed = 0usize;
    let mut failed = 0usize;
    let mut cancelled = false;

    // Pre-mark any items already cancelled before Phase 0 so Vision I2T & LLM expansion skip them.
    for step in &working_steps {
        if control.is_item_cancelled(&step.item.id) && cancelled_ids.insert(step.item.id.clone()) {
            on_event(QueueRunEvent::ItemCancelled {
                work_item_id: step.item.id.clone(),
                message: "Cancelled before start".to_owned(),
            });
        }
    }

    // --- Phase 0: Vision LLM (Image-to-Text) Reference Descriptions ---
    let hub_dir = resolve_hf_hub_dir(hf_home);
    let mut vision_steps: Vec<PlannedStep> = working_steps
        .iter()
        .filter(|s| !cancelled_ids.contains(&s.item.id) && !control.is_item_cancelled(&s.item.id))
        .cloned()
        .collect();
    let vision_failed = prompt_expand::describe_batch_references(
        &system.vision_llm,
        &hub_dir,
        hf_token,
        project_root,
        &mut vision_steps,
        cancel,
        |ev| match ev {
            VisionDescribeEvent::Status {
                work_item_id,
                message,
            } => on_event(QueueRunEvent::ItemStatus {
                work_item_id,
                message,
            }),
            VisionDescribeEvent::Queued { work_item_id } => {
                on_event(QueueRunEvent::ItemQueued { work_item_id });
            }
            VisionDescribeEvent::Described {
                work_item_id,
                input_idx,
                description,
                source_hash,
            } => on_event(QueueRunEvent::ItemReferenceDescribed {
                work_item_id,
                input_idx,
                description,
                source_hash: Some(source_hash),
            }),
            VisionDescribeEvent::Failed {
                work_item_id,
                failure,
            } => {
                let item_name = steps
                    .iter()
                    .find(|s| s.item.id == work_item_id)
                    .map(|s| s.item.name.clone())
                    .unwrap_or_else(|| work_item_id.clone());
                let report = ExecutionReport {
                    work_item_id: work_item_id.clone(),
                    work_item_name: item_name,
                    stage: "Reference Vision LLM (llama-server)".to_owned(),
                    summary: failure.summary.clone(),
                    details: failure.details,
                    exit_code: failure.exit_code,
                };
                failed += 1;
                on_event(QueueRunEvent::ItemFailed {
                    work_item_id,
                    message: failure.summary,
                    report,
                });
            }
        },
    );
    for id in vision_failed {
        failed_ids.insert(id);
    }
    for vstep in vision_steps {
        if let Some(wstep) = working_steps
            .iter_mut()
            .find(|w| w.item.id == vstep.item.id)
        {
            wstep.item.input_descriptions = vstep.item.input_descriptions;
            wstep.item.input_description_hashes = vstep.item.input_description_hashes;
        }
    }

    if cancel.load(Ordering::Relaxed) {
        on_event(QueueRunEvent::QueueCancelled);
        return;
    }

    // --- Phase 1: Local LLM Prompt Expansion (runs & shuts down before diffusion loads) ---
    for step in &working_steps {
        if control.is_item_cancelled(&step.item.id)
            && !failed_ids.contains(&step.item.id)
            && cancelled_ids.insert(step.item.id.clone())
        {
            on_event(QueueRunEvent::ItemCancelled {
                work_item_id: step.item.id.clone(),
                message: "Cancelled before start".to_owned(),
            });
        }
    }
    let mut llm_steps: Vec<PlannedStep> = working_steps
        .iter()
        .filter(|s| {
            !failed_ids.contains(&s.item.id)
                && !cancelled_ids.contains(&s.item.id)
                && !control.is_item_cancelled(&s.item.id)
        })
        .cloned()
        .collect();
    let llm_failed = prompt_expand::expand_batch_prompts(
        &system.local_llm,
        &hub_dir,
        hf_token,
        Some(project_root),
        &mut llm_steps,
        cancel,
        |ev| match ev {
            ExpansionEvent::Status {
                work_item_id,
                message,
            } => on_event(QueueRunEvent::ItemStatus {
                work_item_id,
                message,
            }),
            ExpansionEvent::Queued { work_item_id } => {
                on_event(QueueRunEvent::ItemQueued { work_item_id });
            }
            ExpansionEvent::Expanded {
                work_item_id,
                result,
            } => on_event(QueueRunEvent::ItemPromptExpanded {
                work_item_id,
                expanded_prompt: result.prompt,
                expanded_negative_prompt: result.negative_prompt,
            }),
            ExpansionEvent::AudioExpanded {
                work_item_id,
                result,
            } => on_event(QueueRunEvent::ItemAudioPromptExpanded {
                work_item_id,
                expanded_prompt: result.prompt,
                expanded_negative_prompt: result.negative_prompt,
            }),
            ExpansionEvent::Failed {
                work_item_id,
                failure,
            } => {
                let item_name = steps
                    .iter()
                    .find(|s| s.item.id == work_item_id)
                    .map(|s| s.item.name.clone())
                    .unwrap_or_else(|| work_item_id.clone());
                let report = ExecutionReport {
                    work_item_id: work_item_id.clone(),
                    work_item_name: item_name,
                    stage: "Prompt Expansion (llama-server)".to_owned(),
                    summary: failure.summary.clone(),
                    details: failure.details,
                    exit_code: failure.exit_code,
                };
                failed += 1;
                on_event(QueueRunEvent::ItemFailed {
                    work_item_id,
                    message: failure.summary,
                    report,
                });
            }
        },
    );
    for id in llm_failed {
        failed_ids.insert(id);
    }
    // Merge expanded prompt fields back from `llm_steps` into `working_steps` for Phase 2.
    for lstep in llm_steps {
        if let Some(wstep) = working_steps
            .iter_mut()
            .find(|w| w.item.id == lstep.item.id)
        {
            wstep.item.expanded_prompt = lstep.item.expanded_prompt;
            wstep.item.expanded_negative_prompt = lstep.item.expanded_negative_prompt;
            wstep.item.expanded_source_hash = lstep.item.expanded_source_hash;
            wstep.item.audio.expanded_prompt = lstep.item.audio.expanded_prompt;
            wstep.item.audio.expanded_negative_prompt = lstep.item.audio.expanded_negative_prompt;
            wstep.item.audio.expanded_source_hash = lstep.item.audio.expanded_source_hash;
        }
    }

    if cancel.load(Ordering::Relaxed) {
        on_event(QueueRunEvent::QueueCancelled);
        return;
    }

    // --- Phase 2: Managed Python Worker Execution ---
    let script = match resolve_worker_script() {
        Ok(s) => s,
        Err(msg) => {
            for step in &working_steps {
                if failed_ids.contains(&step.item.id) || cancelled_ids.contains(&step.item.id) {
                    continue;
                }
                failed += 1;
                failed_ids.insert(step.item.id.clone());
                let report = ExecutionReport {
                    work_item_id: step.item.id.clone(),
                    work_item_name: step.item.name.clone(),
                    stage: "Python Worker Startup".to_owned(),
                    summary: msg.clone(),
                    details:
                        "Ensure `worker/main.py` exists relative to the ligma workspace or binary."
                            .to_owned(),
                    exit_code: None,
                };
                on_event(QueueRunEvent::ItemFailed {
                    work_item_id: step.item.id.clone(),
                    message: msg.clone(),
                    report,
                });
            }
            on_event(QueueRunEvent::QueueFinished { completed, failed });
            return;
        }
    };

    let python_bin = resolve_python_bin(&system.python_bin);
    let mut worker: Option<ManagedWorker> = None;
    let mut produced_outputs: HashMap<String, String> = HashMap::new();
    let mut produced_snapshots: HashMap<String, WorkItem> = HashMap::new();
    let mut produced_upstreams: HashMap<String, Vec<WorkItem>> = HashMap::new();
    let mut produced_prov_sources: HashMap<String, Vec<(String, Option<String>)>> = HashMap::new();

    for (idx, step) in working_steps.iter().enumerate() {
        if control.is_all_cancelled() {
            cancelled = true;
            break;
        }

        let item_id = step.item.id.clone();
        if failed_ids.contains(&item_id) || cancelled_ids.contains(&item_id) {
            // Already failed during Phase 1 prompt expansion or cancelled earlier.
            continue;
        }

        if control.is_item_cancelled(&item_id) {
            cancelled_ids.insert(item_id.clone());
            on_event(QueueRunEvent::ItemCancelled {
                work_item_id: item_id,
                message: "Cancelled before start".to_owned(),
            });
            continue;
        }

        // Check if any upstream work item dependency (primary or audio) was cancelled.
        if let Some(cancelled_dep) = step
            .resolved_inputs
            .iter()
            .chain(step.audio_resolved_inputs.iter())
            .find_map(|inp| {
                inp.from_work_item
                    .as_ref()
                    .filter(|dep| cancelled_ids.contains(*dep))
                    .cloned()
            })
        {
            cancelled_ids.insert(item_id.clone());
            on_event(QueueRunEvent::ItemCancelled {
                work_item_id: item_id,
                message: format!(
                    "Skipped because upstream work item `{cancelled_dep}` was cancelled"
                ),
            });
            continue;
        }

        // Check if any upstream work item dependency (primary or audio) failed.
        if let Some(failed_dep) = step
            .resolved_inputs
            .iter()
            .chain(step.audio_resolved_inputs.iter())
            .find_map(|inp| {
                inp.from_work_item
                    .as_ref()
                    .filter(|dep| failed_ids.contains(*dep))
                    .cloned()
            })
        {
            failed += 1;
            failed_ids.insert(item_id.clone());
            let summary = format!("Skipped because upstream work item `{failed_dep}` failed");
            let report = ExecutionReport {
                work_item_id: item_id.clone(),
                work_item_name: step.item.name.clone(),
                stage: "Dependency Check".to_owned(),
                summary: summary.clone(),
                details: format!(
                    "Work item `{}` depends on `{failed_dep}`, which failed earlier in this batch. Inspect `{failed_dep}`'s error report to resolve the root cause.",
                    step.item.name
                ),
                exit_code: None,
            };
            on_event(QueueRunEvent::ItemFailed {
                work_item_id: item_id,
                message: summary,
                report,
            });
            continue;
        }

        // Remap resolved inputs to the actual versioned output paths produced by upstream
        // work items during this run, and allocate a non-colliding output path so prior
        // outputs are never overwritten.
        let effective_inputs: Vec<ResolvedInput> = step
            .resolved_inputs
            .iter()
            .map(|inp| {
                let mut next = inp.clone();
                if let Some(up_id) = &inp.from_work_item
                    && let Some(actual) = produced_outputs.get(up_id)
                {
                    next.path = actual.clone();
                }
                next
            })
            .collect();
        let effective_audio_inputs: Vec<ResolvedInput> = step
            .audio_resolved_inputs
            .iter()
            .map(|inp| {
                let mut next = inp.clone();
                if let Some(up_id) = &inp.from_work_item
                    && let Some(actual) = produced_outputs.get(up_id)
                {
                    next.path = actual.clone();
                }
                next
            })
            .collect();

        // Collect transitive upstream snapshots (in topological execution order) for OutputRecord
        // restore across both primary inputs and audio inputs — including for skipped items so
        // downstream items retain full transitive provenance (`A -> B(skipped) -> C`).
        let mut upstream_items: Vec<WorkItem> = Vec::new();
        let mut seen_up: HashSet<String> = HashSet::new();
        for inp in effective_inputs.iter().chain(effective_audio_inputs.iter()) {
            if let Some(up_id) = &inp.from_work_item {
                if let Some(grandparents) = produced_upstreams.get(up_id) {
                    for gp in grandparents {
                        if seen_up.insert(gp.id.clone()) {
                            upstream_items.push(gp.clone());
                        }
                    }
                }
                if seen_up.insert(up_id.clone())
                    && let Some(snap) = produced_snapshots.get(up_id)
                {
                    upstream_items.push(snap.clone());
                }
            }
        }

        // Collect every concrete input file (primary + audio + prompt_file + transitive upstream
        // sources and outputs) so `.provenance/` retains immutable copies for Restore.
        let mut item_prov_sources: Vec<(String, Option<String>)> = Vec::new();
        for (inp, res) in step.item.inputs.iter().zip(effective_inputs.iter()).chain(
            step.item
                .audio
                .inputs
                .iter()
                .zip(effective_audio_inputs.iter()),
        ) {
            match inp {
                WorkInput::OutputRef { output_id, .. } => {
                    item_prov_sources.push((res.path.clone(), Some(output_id.clone())));
                }
                WorkInput::AssetFile { .. } | WorkInput::WorkItemOutput { .. } => {
                    item_prov_sources.push((res.path.clone(), None));
                }
            }
            if let Some(up_id) = &res.from_work_item
                && let Some(up_sources) = produced_prov_sources.get(up_id)
            {
                item_prov_sources.extend(up_sources.iter().cloned());
            }
        }
        if let Some(pf) = &step.item.prompt_file {
            item_prov_sources.push((pf.clone(), None));
        }
        for up in &upstream_items {
            item_prov_sources.push((up.output_path.clone(), None));
            if let Some(pf) = &up.prompt_file {
                item_prov_sources.push((pf.clone(), None));
            }
            for inp in up.inputs.iter().chain(up.audio.inputs.iter()) {
                if let WorkInput::AssetFile { path, .. } = inp {
                    item_prov_sources.push((path.clone(), None));
                }
            }
        }

        // If `skip_existing_outputs` is enabled AND Rust verified this work item (plus all
        // upstream inputs) is identical to a prior recorded run whose output file still exists
        // on disk, skip it cleanly without touching the Python worker.
        if let Some(existing_path) = &step.skip_unchanged_output {
            let size_bytes = std::fs::metadata(project_root.join(existing_path))
                .map(|m| m.len())
                .unwrap_or(0);
            let mut skipped_item = step.item.clone();
            skipped_item.output_path = existing_path.clone();
            produced_outputs.insert(item_id.clone(), existing_path.clone());
            produced_snapshots.insert(item_id.clone(), skipped_item.clone());
            produced_upstreams.insert(item_id.clone(), upstream_items.clone());
            produced_prov_sources.insert(item_id.clone(), item_prov_sources);
            completed += 1;
            on_event(QueueRunEvent::ItemDone {
                work_item_id: item_id,
                output_path: existing_path.clone(),
                size_bytes,
                skipped: true,
                elapsed_ms: 0,
                produced_item: Box::new(skipped_item),
                upstream_items,
                provenance_blobs: Vec::new(),
            });
            continue;
        }

        let mut effective_item = step.item.clone();
        effective_item.output_path =
            project::allocate_retained_output_path(project_root, &step.item.output_path);

        // Lazily spawn (or respawn after a crash) the Python worker.
        if worker.is_none() {
            match ManagedWorker::spawn(&python_bin, &script, system, hf_token, hf_home) {
                Ok(w) => worker = Some(w),
                Err(msg) => {
                    failed += 1;
                    failed_ids.insert(item_id.clone());
                    let report = ExecutionReport {
                        work_item_id: item_id.clone(),
                        work_item_name: step.item.name.clone(),
                        stage: "Python Worker Startup".to_owned(),
                        summary: msg.clone(),
                        details: format!(
                            "Python binary: {python_bin}\nWorker script: {}\nVerify the Python venv path in System Config.",
                            script.display()
                        ),
                        exit_code: None,
                    };
                    on_event(QueueRunEvent::ItemFailed {
                        work_item_id: item_id,
                        message: msg,
                        report,
                    });
                    // No point retrying the exact same broken binary on every remaining step.
                    for rem in &working_steps[idx + 1..] {
                        if failed_ids.contains(&rem.item.id) || cancelled_ids.contains(&rem.item.id)
                        {
                            continue;
                        }
                        failed += 1;
                        failed_ids.insert(rem.item.id.clone());
                        let rem_summary =
                            "Skipped because Python worker failed to start".to_owned();
                        on_event(QueueRunEvent::ItemFailed {
                            work_item_id: rem.item.id.clone(),
                            message: rem_summary.clone(),
                            report: ExecutionReport {
                                work_item_id: rem.item.id.clone(),
                                work_item_name: rem.item.name.clone(),
                                stage: "Python Worker Startup".to_owned(),
                                summary: rem_summary,
                                details: format!(
                                    "Python binary `{python_bin}` could not be spawned."
                                ),
                                exit_code: None,
                            },
                        });
                    }
                    break;
                }
            }
        }

        let job_id = (idx + 1) as u64;
        let stage_label = format!("Python Worker ({})", step.item.adapter.id());
        on_event(QueueRunEvent::ItemStarted {
            work_item_id: item_id.clone(),
        });

        let mut worker_system = system.clone();
        // Skip decisions are already verified by Rust against `output_history` fingerprints
        // (so modified prompts/tuning always regenerate into a new retained output path).
        worker_system.skip_existing_outputs = false;

        let payload = RunItemCommand {
            id: job_id,
            op: "run_item",
            project_root: project_root.display().to_string(),
            system: &worker_system,
            item: &effective_item,
            resolved_inputs: &effective_inputs,
            audio_resolved_inputs: &effective_audio_inputs,
        };
        let Ok(line) = serde_json::to_string(&payload) else {
            failed += 1;
            failed_ids.insert(item_id.clone());
            let summary = "Failed to serialize worker command".to_owned();
            on_event(QueueRunEvent::ItemFailed {
                work_item_id: item_id.clone(),
                message: summary.clone(),
                report: ExecutionReport {
                    work_item_id: item_id,
                    work_item_name: step.item.name.clone(),
                    stage: stage_label,
                    summary,
                    details: String::new(),
                    exit_code: None,
                },
            });
            continue;
        };

        let w = worker.as_mut().unwrap();
        let stderr_mark = w.stderr_mark();
        let write_ok = w
            .stdin
            .as_mut()
            .is_some_and(|sin| writeln!(sin, "{line}").is_ok() && sin.flush().is_ok());

        if !write_ok {
            let code = w.exit_code();
            let details = w.stderr_since(stderr_mark);
            worker = None; // Drop & force fresh respawn for next independent item.
            failed += 1;
            failed_ids.insert(item_id.clone());
            let summary = "Worker stdin closed unexpectedly".to_owned();
            on_event(QueueRunEvent::ItemFailed {
                work_item_id: item_id.clone(),
                message: summary.clone(),
                report: ExecutionReport {
                    work_item_id: item_id,
                    work_item_name: step.item.name.clone(),
                    stage: stage_label,
                    summary,
                    details,
                    exit_code: code,
                },
            });
            continue;
        }

        let mut cancel_sent_at: Option<Instant> = None;
        let mut worker_crashed = false;
        // Allow `stderr` tqdm loading progress (`Loading pipeline components`, `Downloading ...`)
        // only while the worker is actively inside a model-loading phase; once stdout reports a
        // post-load stage or denoising step, ignore late buffered `stderr` lines so they never
        // overwrite live stage/progress updates.
        let mut allow_stderr_loading = true;
        let mut last_stderr_emit: Option<Instant> = None;
        let mut last_stderr_msg = String::new();
        let mut last_ram_check = Instant::now();
        let mut low_ram_streak: u32 = 0;
        // Discard any stale stderr progress lines left over from a previous item.
        while w.stderr_status_rx.try_recv().is_ok() {}

        loop {
            let mut latest_stderr: Option<String> = None;
            while let Ok(msg) = w.stderr_status_rx.try_recv() {
                latest_stderr = Some(msg);
            }
            if allow_stderr_loading
                && let Some(msg) = latest_stderr
                && msg != last_stderr_msg
                && last_stderr_emit.is_none_or(|prev| prev.elapsed() >= Duration::from_millis(250))
            {
                last_stderr_msg = msg.clone();
                last_stderr_emit = Some(Instant::now());
                on_event(QueueRunEvent::ItemStatus {
                    work_item_id: item_id.clone(),
                    message: msg,
                });
            }

            if control.is_all_cancelled() {
                if cancel_sent_at.is_none() {
                    cancel_sent_at = Some(Instant::now());
                    if let Some(sin) = w.stdin.as_mut() {
                        let _ = writeln!(sin, r#"{{"id":{job_id},"op":"cancel"}}"#);
                        let _ = sin.flush();
                    }
                } else if let Some(since) = cancel_sent_at
                    && since.elapsed() >= Duration::from_millis(200)
                {
                    // Worker is blocked inside model load / heavy GPU step / VAE decode;
                    // terminate immediately so cancellation is instant.
                    w.kill_now();
                    cancelled = true;
                    worker_crashed = true;
                    break;
                }
            } else if control.is_item_cancelled(&item_id) {
                // Targeted per-item kill: terminate the worker child immediately so RAM/VRAM
                // is reclaimed without waiting on heavy kernels/model loads, then respawn a
                // clean worker for the remaining independent items in the batch.
                w.kill_now();
                worker_crashed = true;
                cancelled_ids.insert(item_id.clone());
                on_event(QueueRunEvent::ItemCancelled {
                    work_item_id: item_id.clone(),
                    message: "Killed by user".to_owned(),
                });
                break;
            } else if last_ram_check.elapsed()
                >= Duration::from_millis(if cfg!(target_os = "macos") { 1000 } else { 500 })
            {
                last_ram_check = Instant::now();
                if let Some(pid) = w.pid()
                    && let Some(sample) = sample_host_and_worker_ram(pid)
                {
                    if is_ram_critically_low(sample) {
                        low_ram_streak += 1;
                        if is_ram_emergency_abort(sample) || low_ram_streak >= 2 {
                            w.kill_now();
                            worker_crashed = true;
                            failed += 1;
                            failed_ids.insert(item_id.clone());
                            let summary = if let Some(lvl) = sample.macos_pressure_level
                                && lvl >= 4
                            {
                                format!(
                                    "Aborted on macOS Critical memory pressure (swap {} MiB; {} MiB RAM free)",
                                    sample.swap_used_mb.unwrap_or(0),
                                    sample.available_mb
                                )
                            } else if let Some(swap_mb) = sample.swap_used_mb
                                && swap_mb >= 12_288
                            {
                                format!(
                                    "Aborted to prevent macOS swap-thrash panic ({swap_mb} MiB swap used; {} MiB RAM free)",
                                    sample.available_mb
                                )
                            } else {
                                format!(
                                    "Aborted to prevent system OOM ({} MiB RAM left; worker RSS {} MiB)",
                                    sample.available_mb, sample.worker_rss_mb
                                )
                            };
                            let mut extra_metrics = String::new();
                            if let Some(lvl) = sample.macos_pressure_level {
                                extra_metrics.push_str(&format!(
                                    "macOS VM pressure level: {lvl} (1=Normal, 2=Warn, 4=Critical)\n"
                                ));
                            }
                            if let Some(swap_mb) = sample.swap_used_mb {
                                extra_metrics.push_str(&format!("Host swap used: {swap_mb} MiB\n"));
                            }
                            if let Some(comp_mb) = sample.compressed_mb {
                                extra_metrics
                                    .push_str(&format!("VM compressor occupied: {comp_mb} MiB\n"));
                            }
                            let details = format!(
                                "System RAM watchdog terminated the Python worker before the OS could OOM-kill ligma or kernel-panic.\n\
                                 Host RAM total: {} MiB\n\
                                 Host RAM available: {} MiB\n\
                                 Worker RSS: {} MiB\n\
                                 {extra_metrics}\
                                 Try enabling Staged Unload + Precompute & Unload Text Encoder, lowering resolution/frame count, choosing a smaller GGUF/MLX quant, or disabling pipeline reuse.",
                                sample.total_mb, sample.available_mb, sample.worker_rss_mb
                            );
                            on_event(QueueRunEvent::ItemFailed {
                                work_item_id: item_id.clone(),
                                message: summary.clone(),
                                report: ExecutionReport {
                                    work_item_id: item_id.clone(),
                                    work_item_name: step.item.name.clone(),
                                    stage: "System RAM Watchdog".to_owned(),
                                    summary,
                                    details,
                                    exit_code: Some(137),
                                },
                            });
                            break;
                        }
                    } else {
                        low_ram_streak = 0;
                    }
                }
            }

            let raw = match w.stdout_rx.recv_timeout(Duration::from_millis(40)) {
                Ok(line) => line,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    if control.is_all_cancelled() {
                        cancelled = true;
                        worker_crashed = true;
                        break;
                    }
                    if control.is_item_cancelled(&item_id) {
                        worker_crashed = true;
                        cancelled_ids.insert(item_id.clone());
                        on_event(QueueRunEvent::ItemCancelled {
                            work_item_id: item_id.clone(),
                            message: "Killed by user".to_owned(),
                        });
                        break;
                    }
                    // Wait for child exit & stderr reader EOF so crash output is never truncated.
                    let code = w.exit_code();
                    w.wait_for_stderr_drain(Duration::from_millis(500));
                    let details = w.stderr_since(stderr_mark);
                    worker_crashed = true;
                    failed += 1;
                    failed_ids.insert(item_id.clone());
                    let summary = match code {
                        Some(c) => format!("Python worker crashed with exit code {c}"),
                        None => {
                            "Python worker exited unexpectedly before completing item".to_owned()
                        }
                    };
                    on_event(QueueRunEvent::ItemFailed {
                        work_item_id: item_id.clone(),
                        message: summary.clone(),
                        report: ExecutionReport {
                            work_item_id: item_id.clone(),
                            work_item_name: step.item.name.clone(),
                            stage: stage_label.clone(),
                            summary,
                            details,
                            exit_code: code,
                        },
                    });
                    break;
                }
            };
            {
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                    continue;
                };
                let kind = val.get("event").and_then(|v| v.as_str()).unwrap_or("");
                match kind {
                    "status" => {
                        let msg = val
                            .get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("Working...")
                            .to_owned();
                        let lower_msg = msg.to_ascii_lowercase();
                        allow_stderr_loading = lower_msg.starts_with("loading ")
                            || lower_msg.starts_with("downloading ");
                        on_event(QueueRunEvent::ItemStatus {
                            work_item_id: item_id.clone(),
                            message: msg,
                        });
                    }
                    "progress" => {
                        let cur = val.get("step").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                        let tot = val.get("total").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                        let msg = val
                            .get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_owned();
                        let lower_msg = msg.to_ascii_lowercase();
                        allow_stderr_loading = cur == 0
                            && (lower_msg.starts_with("loading ")
                                || lower_msg.starts_with("downloading "));
                        on_event(QueueRunEvent::ItemProgress {
                            work_item_id: item_id.clone(),
                            step: cur,
                            total: tot,
                            message: msg,
                        });
                    }
                    "done" => {
                        let output_path = val
                            .get("output_path")
                            .and_then(|v| v.as_str())
                            .unwrap_or(&effective_item.output_path)
                            .to_owned();
                        let skipped = val
                            .get("skipped")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        let elapsed_ms =
                            val.get("elapsed_ms").and_then(|v| v.as_u64()).unwrap_or(0);
                        let size_bytes = std::fs::metadata(project_root.join(&output_path))
                            .map(|m| m.len())
                            .unwrap_or(0);
                        let extra_paths: Vec<String> = val
                            .get("extra_output_paths")
                            .and_then(|v| v.as_array())
                            .map(|arr| {
                                arr.iter()
                                    .filter_map(|x| x.as_str().map(str::to_owned))
                                    .collect()
                            })
                            .unwrap_or_default();
                        produced_outputs.insert(item_id.clone(), output_path.clone());
                        let mut snapshot_item = effective_item.clone();
                        snapshot_item.output_path = output_path.clone();
                        produced_snapshots.insert(item_id.clone(), snapshot_item.clone());
                        produced_upstreams.insert(item_id.clone(), upstream_items.clone());
                        let provenance_blobs =
                            project::archive_provenance_inputs(project_root, &item_prov_sources);
                        produced_prov_sources.insert(item_id.clone(), item_prov_sources);
                        completed += 1;
                        on_event(QueueRunEvent::ItemDone {
                            work_item_id: item_id.clone(),
                            output_path,
                            size_bytes,
                            skipped,
                            elapsed_ms,
                            produced_item: Box::new(snapshot_item),
                            upstream_items: upstream_items.clone(),
                            provenance_blobs: provenance_blobs.clone(),
                        });
                        // Record additional batch images (`Num Images > 1`) in output history.
                        for extra_path in extra_paths {
                            let extra_size = std::fs::metadata(project_root.join(&extra_path))
                                .map(|m| m.len())
                                .unwrap_or(0);
                            let mut extra_snap = effective_item.clone();
                            extra_snap.output_path = extra_path.clone();
                            on_event(QueueRunEvent::ItemDone {
                                work_item_id: item_id.clone(),
                                output_path: extra_path,
                                size_bytes: extra_size,
                                skipped: false,
                                elapsed_ms,
                                produced_item: Box::new(extra_snap),
                                upstream_items: upstream_items.clone(),
                                provenance_blobs: provenance_blobs.clone(),
                            });
                        }
                        break;
                    }
                    "cancelled" => {
                        cancelled = true;
                        break;
                    }
                    "error" => {
                        let msg = val
                            .get("message")
                            .and_then(|v| v.as_str())
                            .unwrap_or("unknown worker error")
                            .to_owned();
                        let tb = val
                            .get("details")
                            .and_then(|v| v.as_str())
                            .map(str::to_owned)
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or_else(|| w.stderr_since(stderr_mark));
                        failed += 1;
                        failed_ids.insert(item_id.clone());
                        on_event(QueueRunEvent::ItemFailed {
                            work_item_id: item_id.clone(),
                            message: msg.clone(),
                            report: ExecutionReport {
                                work_item_id: item_id.clone(),
                                work_item_name: step.item.name.clone(),
                                stage: stage_label.clone(),
                                summary: msg,
                                details: tb,
                                exit_code: None,
                            },
                        });
                        break;
                    }
                    _ => {}
                }
            }
        }

        if worker_crashed {
            // Reap crashed worker so the next independent work item gets a fresh process.
            worker = None;
        }
        if cancelled {
            break;
        }
    }

    if cancelled && let Some(w) = worker.as_mut() {
        // Avoid waiting up to 3s in `shutdown_gracefully()` when the user explicitly
        // cancelled the queue.
        w.kill_now();
    }
    drop(worker);

    if cancelled {
        on_event(QueueRunEvent::QueueCancelled);
    } else {
        on_event(QueueRunEvent::QueueFinished { completed, failed });
    }
}

/// Parses a single `tqdm` / `huggingface_hub` / `diffusers` progress line emitted on worker
/// `stderr` (such as checkpoint shard loading or missing-weight downloads during `from_pretrained`)
/// into a concise, ASCII-clean UI status message.
fn parse_worker_stderr_progress(line: &str) -> Option<String> {
    // Expect tqdm pattern: `<label>: <pct>%|<bar>| <counts> [...]`
    let (label_raw, rest) = line.split_once(':')?;
    let label = label_raw.trim();
    if label.is_empty() || label.len() > 80 {
        return None;
    }
    let lower_label = label.to_ascii_lowercase();
    let is_load_or_dl = lower_label.contains("loading ")
        || lower_label.contains("fetching ")
        || lower_label.contains("downloading")
        || lower_label.ends_with(".safetensors")
        || lower_label.ends_with(".bin")
        || lower_label.ends_with(".gguf")
        || lower_label.ends_with(".pt")
        || lower_label.ends_with(".ckpt");
    if !is_load_or_dl {
        return None;
    }

    let pct_pos = rest.find('%')?;
    let pct_str = rest[..pct_pos].trim();
    let pct: u32 = pct_str.parse().ok()?;
    if pct > 100 {
        return None;
    }

    // Extract optional `<done>/<total>` counter after the closing `|` of the progress bar.
    let counter = rest[pct_pos + 1..]
        .split('|')
        .nth(2)
        .map(str::trim)
        .and_then(|tail| tail.split_whitespace().next())
        .filter(|tok| tok.contains('/'));

    let clean_label = if lower_label.ends_with(".safetensors")
        || lower_label.ends_with(".bin")
        || lower_label.ends_with(".gguf")
        || lower_label.ends_with(".pt")
        || lower_label.ends_with(".ckpt")
    {
        format!("Downloading {label}")
    } else if lower_label.starts_with("fetching ") {
        "Downloading model files".to_owned()
    } else {
        label.trim_end_matches('.').to_owned()
    };

    match counter {
        Some(c) => Some(format!("{clean_label}: {pct}% ({c})")),
        None => Some(format!("{clean_label}: {pct}%")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::{InputRole, ModelAdapter, Project, WorkInput, WorkItem};
    use crate::queue::plan_execution;
    use std::fs;
    use std::sync::atomic::AtomicU64;

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn runs_chained_mock_work_items_end_to_end_via_python_worker() {
        let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("ligma-worker-e2e-{}-{seq}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut handle = Project::create(&dir, "Mock Chain").unwrap();
        handle.project.system.python_bin = "python3".to_owned();
        handle.project.system.skip_existing_outputs = false;

        let mut wi1 = WorkItem::new_image("wi-001", "Headshot");
        wi1.adapter = ModelAdapter::Mock;
        wi1.model_id = "mock/flux2".to_owned();
        wi1.tuning.steps = 2;
        wi1.tuning.width = 32;
        wi1.tuning.height = 32;
        wi1.output_path = "outputs/headshot.png".to_owned();

        let mut wi2 = WorkItem::new_image("wi-002", "Composite");
        wi2.adapter = ModelAdapter::Mock;
        wi2.model_id = "mock/flux2".to_owned();
        wi2.tuning.steps = 2;
        wi2.tuning.width = 32;
        wi2.tuning.height = 32;
        wi2.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "wi-001".to_owned(),
            role: InputRole::Reference,
        });
        wi2.output_path = "outputs/composite.png".to_owned();

        let items = vec![wi1, wi2];
        let steps = plan_execution(&items, &["wi-002".to_owned()], true).unwrap();
        assert_eq!(steps.len(), 2);

        let cancel = Arc::new(AtomicBool::new(false));
        let mut events = Vec::new();
        run_queue_blocking(
            &dir,
            &handle.project.system,
            &steps,
            None,
            None,
            &cancel,
            |ev| events.push(ev),
        );

        assert!(dir.join("outputs/headshot.png").is_file());
        assert!(dir.join("outputs/composite.png").is_file());
        assert!(events.iter().any(|e| matches!(
            e,
            QueueRunEvent::QueueFinished {
                completed: 2,
                failed: 0
            }
        )));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn continues_independent_items_after_failure_and_worker_crash() {
        let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ligma-worker-resilience-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut handle = Project::create(&dir, "Resilience Test").unwrap();
        handle.project.system.python_bin = "python3".to_owned();
        handle.project.system.skip_existing_outputs = false;

        // Item 1 fails via Python exception.
        let mut wi_fail = WorkItem::new_image("wi-fail", "Failing Item");
        wi_fail.adapter = ModelAdapter::Mock;
        wi_fail.model_id = "mock/fail".to_owned();
        wi_fail.output_path = "outputs/fail.png".to_owned();

        // Item 2 depends on Item 1 -> must be skipped with dependency report.
        let mut wi_dep = WorkItem::new_image("wi-dep", "Dependent Item");
        wi_dep.adapter = ModelAdapter::Mock;
        wi_dep.model_id = "mock/flux2".to_owned();
        wi_dep.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "wi-fail".to_owned(),
            role: InputRole::Reference,
        });
        wi_dep.output_path = "outputs/dep.png".to_owned();

        // Item 3 hard-crashes the Python worker (os._exit(42)).
        let mut wi_crash = WorkItem::new_image("wi-crash", "Crashing Item");
        wi_crash.adapter = ModelAdapter::Mock;
        wi_crash.model_id = "mock/crash".to_owned();
        wi_crash.output_path = "outputs/crash.png".to_owned();

        // Item 4 is independent -> worker must respawn and complete Item 4!
        let mut wi_ok = WorkItem::new_image("wi-ok", "Healthy Item");
        wi_ok.adapter = ModelAdapter::Mock;
        wi_ok.model_id = "mock/flux2".to_owned();
        wi_ok.tuning.steps = 2;
        wi_ok.tuning.width = 32;
        wi_ok.tuning.height = 32;
        wi_ok.output_path = "outputs/ok.png".to_owned();

        let items = vec![wi_fail, wi_dep, wi_crash, wi_ok];
        let ids: Vec<String> = items.iter().map(|i| i.id.clone()).collect();
        let steps = plan_execution(&items, &ids, true).unwrap();

        let cancel = Arc::new(AtomicBool::new(false));
        let mut events = Vec::new();
        run_queue_blocking(
            &dir,
            &handle.project.system,
            &steps,
            None,
            None,
            &cancel,
            |ev| events.push(ev),
        );

        assert!(dir.join("outputs/ok.png").is_file());
        assert!(!dir.join("outputs/dep.png").is_file());

        let crash_report = events.iter().find_map(|e| match e {
            QueueRunEvent::ItemFailed {
                work_item_id,
                report,
                ..
            } if work_item_id == "wi-crash" => Some(report),
            _ => None,
        });
        let crash_report = crash_report.expect("expected crash report");
        assert_eq!(crash_report.exit_code, Some(42));
        assert!(
            crash_report
                .details
                .contains("Simulated fatal worker crash")
        );

        let fail_report = events.iter().find_map(|e| match e {
            QueueRunEvent::ItemFailed {
                work_item_id,
                report,
                ..
            } if work_item_id == "wi-fail" => Some(report),
            _ => None,
        });
        assert!(
            fail_report
                .expect("expected fail report")
                .details
                .contains("Traceback")
        );

        assert!(events.iter().any(|e| matches!(
            e,
            QueueRunEvent::QueueFinished {
                completed: 1,
                failed: 3
            }
        )));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn skip_existing_skips_identical_run_but_regenerates_when_prompt_changes() {
        let dir =
            std::env::temp_dir().join(format!("ligma-worker-skip-prompt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut handle = Project::create(&dir, "Skip Prompt Test".to_owned()).unwrap();
        handle.project.system.python_bin = "python3".to_owned();
        handle.project.system.skip_existing_outputs = true;

        let mut wi = WorkItem::new_image("img-1", "Portrait");
        wi.adapter = ModelAdapter::Mock;
        wi.model_id = "mock/image".to_owned();
        wi.prompt = "first prompt".to_owned();
        wi.output_path = "outputs/img-1.png".to_owned();
        handle.project.work_items = vec![wi];

        let cancel = Arc::new(AtomicBool::new(false));

        // Run 1: generates outputs/img-1.png
        let mut steps1 =
            crate::queue::plan_execution(&handle.project.work_items, &["img-1".to_owned()], true)
                .unwrap();
        crate::queue::annotate_unchanged_steps(
            &dir,
            &handle.project.output_history,
            &handle.project.system,
            &mut steps1,
        );
        let mut events1 = Vec::new();
        run_queue_blocking(
            &dir,
            &handle.project.system,
            &steps1,
            None,
            None,
            &cancel,
            |ev| events1.push(ev),
        );
        let first_done = events1.iter().find_map(|e| match e {
            QueueRunEvent::ItemDone {
                output_path,
                size_bytes,
                skipped,
                produced_item,
                ..
            } => Some((
                output_path.clone(),
                *size_bytes,
                *skipped,
                (**produced_item).clone(),
            )),
            _ => None,
        });
        let (path1, sz1, skipped1, snap1) = first_done.expect("first run done");
        assert!(!skipped1);
        assert_eq!(path1, "outputs/img-1.png");
        handle.project.record_output(path1, sz1, snap1, Vec::new());

        // Run 2: identical work item -> skipped!
        let mut steps2 =
            crate::queue::plan_execution(&handle.project.work_items, &["img-1".to_owned()], true)
                .unwrap();
        crate::queue::annotate_unchanged_steps(
            &dir,
            &handle.project.output_history,
            &handle.project.system,
            &mut steps2,
        );
        let mut events2 = Vec::new();
        run_queue_blocking(
            &dir,
            &handle.project.system,
            &steps2,
            None,
            None,
            &cancel,
            |ev| events2.push(ev),
        );
        let skipped2 = events2.iter().find_map(|e| match e {
            QueueRunEvent::ItemDone { skipped, .. } => Some(*skipped),
            _ => None,
        });
        assert_eq!(skipped2, Some(true));

        // Run 3: update prompt and requeue -> MUST NOT skip and writes retained outputs/img-1_r2.png!
        handle.project.work_items[0].prompt = "updated dramatic lighting prompt".to_owned();
        let mut steps3 =
            crate::queue::plan_execution(&handle.project.work_items, &["img-1".to_owned()], true)
                .unwrap();
        crate::queue::annotate_unchanged_steps(
            &dir,
            &handle.project.output_history,
            &handle.project.system,
            &mut steps3,
        );
        let mut events3 = Vec::new();
        run_queue_blocking(
            &dir,
            &handle.project.system,
            &steps3,
            None,
            None,
            &cancel,
            |ev| events3.push(ev),
        );
        let third_done = events3.iter().find_map(|e| match e {
            QueueRunEvent::ItemDone {
                output_path,
                skipped,
                ..
            } => Some((output_path.clone(), *skipped)),
            _ => None,
        });
        assert_eq!(third_done, Some(("outputs/img-1_r2.png".to_owned(), false)));
        assert!(dir.join("outputs/img-1.png").is_file());
        assert!(dir.join("outputs/img-1_r2.png").is_file());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_diffusers_and_hf_download_stderr_progress_lines() {
        assert_eq!(
            parse_worker_stderr_progress(
                "Loading pipeline components...:  60%|██████    | 3/5 [00:02<00:01,  1.42it/s]"
            ),
            Some("Loading pipeline components: 60% (3/5)".to_owned())
        );
        assert_eq!(
            parse_worker_stderr_progress(
                "diffusion_pytorch_model.safetensors:  42%|████▏     | 3.15G/7.50G [00:40<00:55, 78.2MB/s]"
            ),
            Some("Downloading diffusion_pytorch_model.safetensors: 42% (3.15G/7.50G)".to_owned())
        );
        assert_eq!(
            parse_worker_stderr_progress("Fetching 12 files:  75%|███████▌  | 9/12 [00:32<00:10]"),
            Some("Downloading model files: 75% (9/12)".to_owned())
        );
        // Unrelated denoising bars or random warnings should not hijack status.
        assert_eq!(
            parse_worker_stderr_progress("100%|██████████| 4/4 [00:05<00:00]"),
            None
        );
    }

    #[test]
    fn drain_worker_stderr_captures_windows_crlf_and_handles_tqdm_cr() {
        let input = b"Loading pipeline components...:  50%|#####     | 2/4 [00:01<00:01]\rLoading pipeline components...: 100%|##########| 4/4 [00:02<00:00]\r\nSimulated fatal worker crash on `crash`\r\n";
        let buf = Arc::new(Mutex::new(StderrRing::default()));
        let (tx, rx) = std::sync::mpsc::channel::<String>();

        drain_worker_stderr(std::io::Cursor::new(&input[..]), &buf, &tx);

        let statuses: Vec<String> = rx.try_iter().collect();
        assert_eq!(
            statuses,
            vec![
                "Loading pipeline components: 50% (2/4)".to_owned(),
                "Loading pipeline components: 100% (4/4)".to_owned(),
            ]
        );
        let lines = buf.lock().unwrap().lines.clone();
        assert_eq!(lines.len(), 2);
        assert!(lines[1].contains("Simulated fatal worker crash"));
    }

    #[test]
    fn worker_archives_asset_provenance_so_deleted_asset_restores_from_output() {
        let dir = std::env::temp_dir().join(format!("ligma-worker-prov-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut handle = crate::project::Project::create(&dir, "Worker Provenance").unwrap();
        handle.project.system.python_bin = "python3".to_owned();
        handle.project.system.skip_existing_outputs = false;

        std::fs::write(dir.join("assets/char_ref.png"), b"CHARACTER-REF-PNG").unwrap();
        let mut wi = WorkItem::new_image("img-1", "Character Shot");
        wi.adapter = crate::project::ModelAdapter::Mock;
        wi.model_id = "mock/image".to_owned();
        wi.output_path = "outputs/char_shot.png".to_owned();
        wi.inputs.push(WorkInput::AssetFile {
            path: "assets/char_ref.png".to_owned(),
            role: crate::project::InputRole::Reference,
        });
        handle.project.work_items = vec![wi];

        let steps =
            crate::queue::plan_execution(&handle.project.work_items, &["img-1".to_owned()], true)
                .unwrap();
        let cancel = Arc::new(AtomicBool::new(false));
        let mut events = Vec::new();
        run_queue_blocking(
            &dir,
            &handle.project.system,
            &steps,
            None,
            None,
            &cancel,
            |ev| events.push(ev),
        );

        let (out_path, sz, produced, upstreams, blobs) = events
            .into_iter()
            .find_map(|ev| match ev {
                QueueRunEvent::ItemDone {
                    output_path,
                    size_bytes,
                    produced_item,
                    upstream_items,
                    provenance_blobs,
                    ..
                } => Some((
                    output_path,
                    size_bytes,
                    *produced_item,
                    upstream_items,
                    provenance_blobs,
                )),
                _ => None,
            })
            .expect("worker should emit ItemDone");

        assert_eq!(blobs.len(), 1);
        assert_eq!(blobs[0].original_path, "assets/char_ref.png");
        assert!(dir.join(&blobs[0].blob_path).is_file());

        let rec = handle
            .project
            .record_output_with_provenance(out_path, sz, produced, upstreams, blobs);

        // Delete both the work item and its reference asset on disk.
        handle.project.work_items.clear();
        std::fs::remove_file(dir.join("assets/char_ref.png")).unwrap();
        assert!(!dir.join("assets/char_ref.png").exists());

        // Restoring from the output brings the deleted asset copy right back!
        let outcome = handle
            .project
            .restore_single_work_item_from_record(&rec.id, Some(&dir))
            .unwrap();
        assert_eq!(
            outcome.restored_files,
            vec!["assets/char_ref.png".to_owned()]
        );
        assert_eq!(
            std::fs::read(dir.join("assets/char_ref.png")).unwrap(),
            b"CHARACTER-REF-PNG"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn proc_ram_parsers_and_critical_low_ram_watchdog_thresholds() {
        let meminfo = "\
MemTotal:       32768000 kB\n\
MemFree:          250000 kB\n\
MemAvailable:    1000000 kB\n";
        assert_eq!(parse_proc_meminfo_mb(meminfo), Some((32_000, 976)));

        let status = "\
Name:\tpython\n\
VmSize:\t30000000 kB\n\
VmRSS:\t24576000 kB\n";
        assert_eq!(parse_proc_status_rss_mb(status), Some(24_000));

        // 32 GiB RAM -> 4% floor = 1280 MiB. 976 MiB available + 24 GiB worker RSS -> triggers!
        assert!(is_ram_critically_low(HostRamSample {
            total_mb: 32_000,
            available_mb: 976,
            worker_rss_mb: 24_000,
            macos_pressure_level: None,
            swap_used_mb: None,
            compressed_mb: None,
        }));
        // Plenty of RAM available -> does not trigger.
        assert!(!is_ram_critically_low(HostRamSample {
            total_mb: 32_000,
            available_mb: 4_000,
            worker_rss_mb: 24_000,
            macos_pressure_level: None,
            swap_used_mb: None,
            compressed_mb: None,
        }));
        // Tiny worker (< 1 GiB RSS on Linux) -> never triggers even if another app consumed RAM.
        assert!(!is_ram_critically_low(HostRamSample {
            total_mb: 32_000,
            available_mb: 500,
            worker_rss_mb: 256,
            macos_pressure_level: None,
            swap_used_mb: None,
            compressed_mb: None,
        }));

        // macOS parsers & emergency / swap-thrash watchdog thresholds.
        assert_eq!(
            parse_macos_swapusage_used_mb(
                "total = 16384.00M  used = 15232.50M  free = 1151.50M  (encrypted)"
            ),
            Some(15_233)
        );
        assert_eq!(
            parse_macos_swapusage_used_mb("total = 64.00G  used = 28.50G  free = 35.50G"),
            Some(29_184)
        );
        assert_eq!(parse_macos_pressure_level("4\n"), Some(4));
        assert_eq!(parse_macos_ps_rss_mb("  2097152 \n"), Some(2048));
        let vm_stat_sample = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages active:                                3000000.
Pages wired down:                            2000000.
Pages occupied by compressor:                2500000.
";
        let (avail_mb, comp_mb) =
            parse_macos_vm_stat_watchdog(vm_stat_sample, 131_072).expect("vm_stat");
        assert_eq!(comp_mb, 2_500_000 * 16_384 / (1024 * 1024));
        assert_eq!(avail_mb, 131_072 - (7_500_000u64 * 16_384 / (1024 * 1024)));

        // macOS Critical VM pressure (4) triggers emergency immediate abort even with swap still small.
        let mac_crit = HostRamSample {
            total_mb: 131_072,
            available_mb: 12_000,
            worker_rss_mb: 512,
            macos_pressure_level: Some(4),
            swap_used_mb: Some(4_096),
            compressed_mb: Some(20_000),
        };
        assert!(is_ram_emergency_abort(mac_crit));
        assert!(is_ram_critically_low(mac_crit));

        // macOS runaway swap (>= 32 GiB) triggers emergency abort well before 84 swapfiles.
        let mac_swap_runaway = HostRamSample {
            total_mb: 131_072,
            available_mb: 18_000,
            worker_rss_mb: 1_024,
            macos_pressure_level: Some(2),
            swap_used_mb: Some(33_000),
            compressed_mb: Some(30_000),
        };
        assert!(is_ram_emergency_abort(mac_swap_runaway));
        assert!(is_ram_critically_low(mac_swap_runaway));

        // Normal macOS session with zero swap and level 1 never triggers.
        let mac_ok = HostRamSample {
            total_mb: 131_072,
            available_mb: 80_000,
            worker_rss_mb: 40_000,
            macos_pressure_level: Some(1),
            swap_used_mb: Some(0),
            compressed_mb: Some(1_024),
        };
        assert!(!is_ram_emergency_abort(mac_ok));
        assert!(!is_ram_critically_low(mac_ok));
    }

    #[test]
    fn cancel_single_item_skips_dependents_and_continues_remaining_batch() {
        let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ligma-worker-item-cancel-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut handle = Project::create(&dir, "Per-Item Cancel Test").unwrap();
        handle.project.system.python_bin = "python3".to_owned();
        handle.project.system.skip_existing_outputs = false;

        let mut wi_skip = WorkItem::new_image("wi-skip", "Skipped Root");
        wi_skip.adapter = ModelAdapter::Mock;
        wi_skip.model_id = "mock/flux2".to_owned();
        wi_skip.output_path = "outputs/skip.png".to_owned();

        let mut wi_dep = WorkItem::new_image("wi-dep", "Dependent of Skipped");
        wi_dep.adapter = ModelAdapter::Mock;
        wi_dep.model_id = "mock/flux2".to_owned();
        wi_dep.inputs.push(WorkInput::WorkItemOutput {
            work_item_id: "wi-skip".to_owned(),
            role: InputRole::Reference,
        });
        wi_dep.output_path = "outputs/dep.png".to_owned();

        let mut wi_keep = WorkItem::new_image("wi-keep", "Independent Survivor");
        wi_keep.adapter = ModelAdapter::Mock;
        wi_keep.model_id = "mock/flux2".to_owned();
        wi_keep.tuning.steps = 2;
        wi_keep.tuning.width = 32;
        wi_keep.tuning.height = 32;
        wi_keep.output_path = "outputs/keep.png".to_owned();

        let items = vec![wi_skip, wi_dep, wi_keep];
        let ids: Vec<String> = items.iter().map(|i| i.id.clone()).collect();
        let steps = plan_execution(&items, &ids, true).unwrap();

        let control = QueueCancelControl::new();
        control.cancel_item("wi-skip");

        let mut events = Vec::new();
        run_queue_blocking_with_control(
            &dir,
            &handle.project.system,
            &steps,
            None,
            None,
            &control,
            |ev| events.push(ev),
        );

        assert!(!dir.join("outputs/skip.png").exists());
        assert!(!dir.join("outputs/dep.png").exists());
        assert!(dir.join("outputs/keep.png").is_file());
        assert!(events.iter().any(|e| matches!(
            e,
            QueueRunEvent::ItemCancelled { work_item_id, .. } if work_item_id == "wi-skip"
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            QueueRunEvent::ItemCancelled { work_item_id, .. } if work_item_id == "wi-dep"
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            QueueRunEvent::QueueFinished {
                completed: 1,
                failed: 0
            }
        )));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kill_inflight_item_terminates_worker_and_completes_next_item() {
        let seq = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ligma-worker-inflight-kill-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut handle = Project::create(&dir, "In-Flight Kill Test").unwrap();
        handle.project.system.python_bin = "python3".to_owned();
        handle.project.system.skip_existing_outputs = false;

        let mut wi_slow = WorkItem::new_image("wi-slow", "Slow Item");
        wi_slow.adapter = ModelAdapter::Mock;
        wi_slow.model_id = "mock/flux2".to_owned();
        wi_slow.tuning.steps = 8;
        wi_slow
            .tuning
            .extra
            .insert("mock_step_delay_ms".to_owned(), serde_json::json!(250));
        wi_slow.tuning.width = 32;
        wi_slow.tuning.height = 32;
        wi_slow.output_path = "outputs/slow.png".to_owned();

        let mut wi_next = WorkItem::new_image("wi-next", "Next Healthy Item");
        wi_next.adapter = ModelAdapter::Mock;
        wi_next.model_id = "mock/flux2".to_owned();
        wi_next.tuning.steps = 2;
        wi_next.tuning.width = 32;
        wi_next.tuning.height = 32;
        wi_next.output_path = "outputs/next.png".to_owned();

        let items = vec![wi_slow, wi_next];
        let ids: Vec<String> = items.iter().map(|i| i.id.clone()).collect();
        let steps = plan_execution(&items, &ids, true).unwrap();

        let control = QueueCancelControl::new();
        let control_cb = control.clone();
        let mut killed = false;
        let mut events = Vec::new();
        run_queue_blocking_with_control(
            &dir,
            &handle.project.system,
            &steps,
            None,
            None,
            &control,
            |ev| {
                if !killed
                    && matches!(
                        &ev,
                        QueueRunEvent::ItemProgress { work_item_id, .. }
                        | QueueRunEvent::ItemStatus { work_item_id, .. }
                            if work_item_id == "wi-slow"
                    )
                {
                    killed = true;
                    control_cb.cancel_item("wi-slow");
                }
                events.push(ev);
            },
        );

        assert!(!dir.join("outputs/slow.png").exists());
        assert!(dir.join("outputs/next.png").is_file());
        assert!(events.iter().any(|e| matches!(
            e,
            QueueRunEvent::ItemCancelled { work_item_id, .. } if work_item_id == "wi-slow"
        )));
        assert!(events.iter().any(|e| matches!(
            e,
            QueueRunEvent::QueueFinished {
                completed: 1,
                failed: 0
            }
        )));

        let _ = fs::remove_dir_all(&dir);
    }
}
