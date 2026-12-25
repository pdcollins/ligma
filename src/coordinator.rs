//! Shared local + remote `JobCoordinator` serializing GPU execution across local UI runs,
//! remote LAN job submissions, and on-demand Vision I2T / prompt expansion requests.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;
use std::time::Instant;

use crate::bundle::JobBundleSpec;
use crate::network::protocol::{
    JOB_SEQ, JobOwner, JobPhase, LocalNodeSnapshot, QueuedJobItemSummary, QueuedJobSummary,
    RemoteJobStatus, RemoteOutputMeta, RemoteReferenceDescription,
};
use crate::project::SystemConfig;
use crate::queue::{PlannedStep, WorkItemRunState};
use crate::worker::{self, QueueCancelControl, QueueRunEvent};
use crate::workspace::ExecutionReport;

// ---------------------------------------------------------------------------
// Shared Local + Remote JobCoordinator (Serialized GPU Execution Queue)
// ---------------------------------------------------------------------------

struct JobRecord {
    summary: QueuedJobSummary,
    item_states: BTreeMap<String, WorkItemRunState>,
    reference_descriptions: Vec<RemoteReferenceDescription>,
    expanded_prompts: BTreeMap<String, (String, Option<String>)>,
    expanded_audio_prompts: BTreeMap<String, (String, Option<String>)>,
    reports: BTreeMap<String, ExecutionReport>,
    outputs: Vec<RemoteOutputMeta>,
    control: QueueCancelControl,
    staging_dir: Option<PathBuf>,
}

type LocalEventCallback = Box<dyn FnMut(QueueRunEvent) + Send>;

struct PendingJobTask {
    job_id: String,
    project_root: PathBuf,
    system: SystemConfig,
    steps: Vec<PlannedStep>,
    control: QueueCancelControl,
    local_cb: Option<LocalEventCallback>,
}

struct CoordinatorInner {
    pending: VecDeque<PendingJobTask>,
    order: Vec<String>,
    records: HashMap<String, JobRecord>,
    finish_seq: u64,
    active_llm_task: bool,
    shutdown: bool,
}

type QueueNotifyFn = Arc<Mutex<Option<Box<dyn Fn() + Send + Sync>>>>;

/// RAII handle for an active on-demand remote LLM / Vision task registered in `JobCoordinator`.
/// Exposes a shared cancel flag wired to the server's Working Queue Cancel button, serializes
/// GPU access against queued diffusion jobs, and guarantees clean finalization on drop.
pub struct RemoteLlmJobGuard {
    inner: Arc<(Mutex<CoordinatorInner>, Condvar)>,
    notify: QueueNotifyFn,
    job_id: String,
    cancel: Arc<AtomicBool>,
    started_at: Instant,
    finished: bool,
}

impl RemoteLlmJobGuard {
    pub fn cancel_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    pub fn finish_ok(mut self, message: impl Into<String>) {
        self.finalize(
            JobPhase::Completed,
            WorkItemRunState::Completed,
            message.into(),
        );
    }

    pub fn finish_err(mut self, message: impl Into<String>) {
        let msg = message.into();
        if self.cancel.load(Ordering::Relaxed) {
            self.finalize(
                JobPhase::Cancelled,
                WorkItemRunState::Cancelled,
                "Cancelled".to_owned(),
            );
        } else {
            self.finalize(
                JobPhase::Failed,
                WorkItemRunState::Failed {
                    message: msg.clone(),
                },
                format!("Failed: {msg}"),
            );
        }
    }

    fn finalize(&mut self, phase: JobPhase, item_state: WorkItemRunState, message: String) {
        if self.finished {
            return;
        }
        self.finished = true;
        let elapsed_ms = self.started_at.elapsed().as_millis() as u64;
        let (lock, cv) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            guard.active_llm_task = false;
            guard.finish_seq += 1;
            let seq = guard.finish_seq;
            if let Some(rec) = guard.records.get_mut(&self.job_id) {
                rec.summary.phase = phase;
                rec.summary.active_item_name = None;
                rec.summary.active_message = message;
                rec.summary.active_step = 0;
                rec.summary.active_total = 0;
                match phase {
                    JobPhase::Completed => rec.summary.completed_items = 1,
                    JobPhase::Failed => rec.summary.failed_items = 1,
                    _ => {}
                }
                for item in &mut rec.summary.items {
                    item.state = item_state.clone();
                    item.elapsed_ms = Some(elapsed_ms);
                    item.finish_seq = seq;
                }
                for st in rec.item_states.values_mut() {
                    *st = item_state.clone();
                }
            }
            cv.notify_one();
        }
        JobCoordinator::fire_notify(&self.notify);
    }
}

impl Drop for RemoteLlmJobGuard {
    fn drop(&mut self) {
        if !self.finished {
            self.finalize(
                JobPhase::Cancelled,
                WorkItemRunState::Cancelled,
                "Cancelled".to_owned(),
            );
        }
    }
}

/// Thread-safe unified execution queue that serializes BOTH local user jobs, incoming
/// remote LAN client jobs, and remote on-demand LLM/Vision tasks onto one GPU loop so
/// models never collide in VRAM.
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
                finish_seq: 0,
                active_llm_task: false,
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

    /// Acquires exclusive GPU access for an on-demand remote LLM / Vision request and registers
    /// it in the server's Working Queue (`IN PROGRESS`) with a shared cancel flag so the server
    /// UI displays live status, prevents VRAM collisions with queued jobs, and supports Cancel.
    #[allow(clippy::too_many_arguments)]
    pub fn begin_remote_llm_task(
        &self,
        client_name: String,
        client_addr: String,
        project_name: String,
        item_name: String,
        kind_badge: &str,
        subtitle: String,
        status_message: String,
    ) -> Result<RemoteLlmJobGuard, &'static str> {
        let job_id = Self::next_job_id("llm");
        let cancel = Arc::new(AtomicBool::new(false));
        let display_client = if client_name.trim().is_empty() {
            client_addr.clone()
        } else {
            client_name
        };
        let display_project = if project_name.trim().is_empty() {
            "Remote LLM".to_owned()
        } else {
            project_name
        };
        let running_state = WorkItemRunState::Running {
            step: 0,
            total: 0,
            message: status_message.clone(),
        };
        let item_id = format!("{job_id}::task");
        let mut item_states = BTreeMap::new();
        item_states.insert(item_id.clone(), running_state.clone());

        let summary = QueuedJobSummary {
            job_id: job_id.clone(),
            owner: JobOwner::Remote {
                client_name: display_client,
                client_addr,
            },
            project_name: display_project,
            phase: JobPhase::Running,
            total_items: 1,
            completed_items: 0,
            failed_items: 0,
            active_item_name: Some(item_name.clone()),
            active_message: status_message,
            active_step: 0,
            active_total: 0,
            items: vec![QueuedJobItemSummary {
                item_id,
                source_work_item_id: None,
                is_variation: false,
                name: item_name,
                kind_badge: kind_badge.to_owned(),
                subtitle,
                state: running_state,
                output_path: None,
                elapsed_ms: None,
                finish_seq: 0,
                dismissed: false,
            }],
        };

        let (lock, _) = &*self.inner;
        {
            let Ok(mut guard) = lock.lock() else {
                return Err("Server coordinator lock poisoned");
            };
            if guard.active_llm_task {
                return Err("Server GPU is busy running another LLM request; retry shortly.");
            }
            if guard.records.values().any(|r| r.summary.phase.is_active()) {
                return Err(
                    "Server GPU is busy running a queued job; wait for it to finish or cancel it first.",
                );
            }
            guard.active_llm_task = true;
            guard.order.push(job_id.clone());
            guard.records.insert(
                job_id.clone(),
                JobRecord {
                    summary,
                    item_states,
                    reference_descriptions: Vec::new(),
                    expanded_prompts: BTreeMap::new(),
                    expanded_audio_prompts: BTreeMap::new(),
                    reports: BTreeMap::new(),
                    outputs: Vec::new(),
                    control: QueueCancelControl::from_flag(Arc::clone(&cancel)),
                    staging_dir: None,
                },
            );
        }
        Self::fire_notify(&self.notify);

        Ok(RemoteLlmJobGuard {
            inner: Arc::clone(&self.inner),
            notify: Arc::clone(&self.notify),
            job_id,
            cancel,
            started_at: Instant::now(),
            finished: false,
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
        let control = QueueCancelControl::new();
        let cancel = control.flag();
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
            items: QueuedJobItemSummary::from_planned_steps(&steps),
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
                    expanded_audio_prompts: BTreeMap::new(),
                    reports: BTreeMap::new(),
                    outputs: Vec::new(),
                    control: control.clone(),
                    staging_dir: None,
                },
            );
            guard.pending.push_back(PendingJobTask {
                job_id: job_id.clone(),
                project_root,
                system,
                steps,
                control,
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
        let control = QueueCancelControl::new();

        // Never trust client-supplied executable paths or extra CLI arguments on the server.
        // Always resolve the server host's own Python venv & llama-server binaries.
        spec.system.sanitize_untrusted_binaries();
        spec.system.python_bin = crate::worker::resolve_python_bin("");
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
            items: QueuedJobItemSummary::from_planned_steps(&spec.steps),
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
                    expanded_audio_prompts: BTreeMap::new(),
                    reports: BTreeMap::new(),
                    outputs: Vec::new(),
                    control: control.clone(),
                    staging_dir: Some(staging_dir.clone()),
                },
            );
            guard.pending.push_back(PendingJobTask {
                job_id: job_id.clone(),
                project_root: staging_dir,
                system: spec.system,
                steps: spec.steps,
                control,
                local_cb: None,
            });
            cv.notify_one();
        }
        Self::fire_notify(&self.notify);
        job_id
    }

    pub fn cancel_job(&self, job_id: &str) -> bool {
        let mut found = false;
        let mut cancelled_cb = None;
        let (lock, _) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            let mut next_seq = guard.finish_seq;
            if let Some(rec) = guard.records.get_mut(job_id) {
                found = true;
                rec.control.cancel_all();
                if rec.summary.phase == JobPhase::Queued {
                    rec.summary.phase = JobPhase::Cancelled;
                    rec.summary.active_message = "Cancelled before start".to_owned();
                    for item in &mut rec.summary.items {
                        if !item.state.is_terminal() {
                            next_seq += 1;
                            item.state = WorkItemRunState::Cancelled;
                            item.finish_seq = next_seq;
                        }
                    }
                    for st in rec.item_states.values_mut() {
                        if !st.is_terminal() {
                            *st = WorkItemRunState::Cancelled;
                        }
                    }
                } else if rec.summary.phase == JobPhase::Running {
                    rec.summary.active_message = "Cancelling...".to_owned();
                }
            }
            guard.finish_seq = next_seq;
            // If still waiting in pending queue, drop it immediately and invoke its callback
            // AFTER releasing the coordinator mutex to prevent re-entrant deadlocks.
            if let Some(pos) = guard.pending.iter().position(|t| t.job_id == job_id)
                && let Some(task) = guard.pending.remove(pos)
            {
                cancelled_cb = task.local_cb;
            }
        }
        if let Some(mut cb) = cancelled_cb {
            cb(QueueRunEvent::QueueCancelled);
        }
        if found {
            Self::fire_notify(&self.notify);
        }
        found
    }

    /// Kills or skips a single item inside an active or queued job without aborting independent
    /// remaining items in the batch. For a single-item job, delegates to `cancel_job`.
    pub fn cancel_job_item(&self, job_id: &str, item_id: &str) -> bool {
        let should_cancel_whole_job = {
            let (lock, _) = &*self.inner;
            let Ok(guard) = lock.lock() else {
                return false;
            };
            let Some(rec) = guard.records.get(job_id) else {
                return false;
            };
            if !rec.summary.phase.is_active() {
                return false;
            }
            rec.summary.items.len() <= 1
        };
        if should_cancel_whole_job {
            return self.cancel_job(job_id);
        }

        let mut found = false;
        let mut cancelled_cb = None;
        let (lock, _) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            let mut next_seq = guard.finish_seq;
            let mut all_items_terminal_while_queued = false;
            if let Some(rec) = guard.records.get_mut(job_id)
                && rec.summary.phase.is_active()
                && let Some(item) = rec
                    .summary
                    .items
                    .iter_mut()
                    .find(|i| i.item_id == item_id && !i.state.is_terminal())
            {
                found = true;
                rec.control.cancel_item(item_id);
                match &mut item.state {
                    WorkItemRunState::Running { message, .. } => {
                        *message = "Killing item...".to_owned();
                        rec.summary.active_message = "Killing item...".to_owned();
                    }
                    WorkItemRunState::Queued | WorkItemRunState::Idle => {
                        next_seq += 1;
                        item.state = WorkItemRunState::Cancelled;
                        item.finish_seq = next_seq;
                        rec.item_states
                            .insert(item_id.to_owned(), WorkItemRunState::Cancelled);
                    }
                    _ => {}
                }
                if rec.summary.phase == JobPhase::Queued
                    && rec.summary.items.iter().all(|i| i.state.is_terminal())
                {
                    rec.summary.phase = JobPhase::Cancelled;
                    rec.summary.active_message = "Cancelled before start".to_owned();
                    all_items_terminal_while_queued = true;
                }
            }
            guard.finish_seq = next_seq;
            if all_items_terminal_while_queued
                && let Some(pos) = guard.pending.iter().position(|t| t.job_id == job_id)
                && let Some(task) = guard.pending.remove(pos)
            {
                cancelled_cb = task.local_cb;
            }
        }
        if let Some(mut cb) = cancelled_cb {
            cb(QueueRunEvent::QueueCancelled);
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

    pub fn clear_finished(&self) {
        let mut dirs_to_remove = Vec::new();
        let (lock, _) = &*self.inner;
        if let Ok(mut guard) = lock.lock() {
            let mut to_remove = Vec::new();
            for (id, rec) in &mut guard.records {
                if !rec.summary.phase.is_active() {
                    to_remove.push(id.clone());
                } else {
                    for item in &mut rec.summary.items {
                        if item.state.is_terminal() {
                            item.dismissed = true;
                        }
                    }
                }
            }
            let removed_set: BTreeSet<String> = to_remove.into_iter().collect();
            for id in &removed_set {
                if let Some(rec) = guard.records.remove(id)
                    && let Some(dir) = rec.staging_dir
                {
                    dirs_to_remove.push(dir);
                }
            }
            guard.order.retain(|id| !removed_set.contains(id));
        }
        if !dirs_to_remove.is_empty() {
            let _ = std::thread::Builder::new()
                .name("ligma-coord-cleanup".to_owned())
                .spawn(move || {
                    for dir in dirs_to_remove {
                        let _ = fs::remove_dir_all(dir);
                    }
                });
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
            expanded_audio_prompts: rec.expanded_audio_prompts.clone(),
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
        let dir_to_remove = {
            let Ok(mut guard) = lock.lock() else {
                return false;
            };
            let Some(rec) = guard.records.get_mut(job_id) else {
                return false;
            };
            if rec.summary.phase.is_active() {
                return false;
            }
            rec.staging_dir.take()
        };
        if let Some(dir) = dir_to_remove {
            let _ = fs::remove_dir_all(dir);
        }
        true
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
                while (guard.pending.is_empty() || guard.active_llm_task) && !guard.shutdown {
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
            worker::run_queue_blocking_with_control(
                &task.project_root,
                &task.system,
                &task.steps,
                hf_token.as_deref(),
                hf_home.as_deref(),
                &task.control,
                |ev| {
                    if let Ok(mut guard) = lock.lock() {
                        let mut next_seq = guard.finish_seq;
                        if let Some(rec) = guard.records.get_mut(&job_id) {
                            let demote_other_running = |rec: &mut JobRecord, active_id: &str| {
                                for item in &mut rec.summary.items {
                                    if item.item_id != active_id
                                        && matches!(item.state, WorkItemRunState::Running { .. })
                                    {
                                        item.state = WorkItemRunState::Queued;
                                    }
                                }
                                for (k, st) in rec.item_states.iter_mut() {
                                    if k != active_id
                                        && matches!(st, WorkItemRunState::Running { .. })
                                    {
                                        *st = WorkItemRunState::Queued;
                                    }
                                }
                            };
                            match &ev {
                                QueueRunEvent::RemoteJobAssigned { .. }
                                | QueueRunEvent::BatchQueued { .. } => {}
                                QueueRunEvent::ItemQueued { work_item_id } => {
                                    let is_terminal = rec
                                        .item_states
                                        .get(work_item_id)
                                        .is_some_and(WorkItemRunState::is_terminal);
                                    if !is_terminal {
                                        rec.item_states
                                            .insert(work_item_id.clone(), WorkItemRunState::Queued);
                                        if let Some(item) = rec
                                            .summary
                                            .items
                                            .iter_mut()
                                            .find(|i| i.item_id == *work_item_id)
                                            && !item.state.is_terminal()
                                        {
                                            item.state = WorkItemRunState::Queued;
                                        }
                                        if !rec.summary.items.iter().any(|i| {
                                            matches!(i.state, WorkItemRunState::Running { .. })
                                        }) {
                                            rec.summary.active_item_name = None;
                                            rec.summary.active_step = 0;
                                            rec.summary.active_total = 0;
                                        }
                                    }
                                }
                                QueueRunEvent::ItemStarted { work_item_id } => {
                                    let is_terminal = rec
                                        .item_states
                                        .get(work_item_id)
                                        .is_some_and(WorkItemRunState::is_terminal);
                                    if !is_terminal {
                                        demote_other_running(rec, work_item_id);
                                        let st = WorkItemRunState::Running {
                                            step: 0,
                                            total: 0,
                                            message: "Starting...".to_owned(),
                                        };
                                        rec.item_states.insert(work_item_id.clone(), st.clone());
                                        if let Some(item) = rec
                                            .summary
                                            .items
                                            .iter_mut()
                                            .find(|i| i.item_id == *work_item_id)
                                            && !item.state.is_terminal()
                                        {
                                            item.state = st;
                                        }
                                        rec.summary.active_item_name =
                                            item_names.get(work_item_id).cloned();
                                        rec.summary.active_message = "Starting...".to_owned();
                                        rec.summary.active_step = 0;
                                        rec.summary.active_total = 0;
                                    }
                                }
                                QueueRunEvent::ItemStatus {
                                    work_item_id,
                                    message,
                                } => {
                                    let is_terminal = rec
                                        .item_states
                                        .get(work_item_id)
                                        .is_some_and(WorkItemRunState::is_terminal);
                                    if !is_terminal {
                                        demote_other_running(rec, work_item_id);
                                        let st = WorkItemRunState::Running {
                                            step: 0,
                                            total: 0,
                                            message: message.clone(),
                                        };
                                        rec.item_states.insert(work_item_id.clone(), st.clone());
                                        if let Some(item) = rec
                                            .summary
                                            .items
                                            .iter_mut()
                                            .find(|i| i.item_id == *work_item_id)
                                            && !item.state.is_terminal()
                                        {
                                            item.state = st;
                                        }
                                        rec.summary.active_item_name =
                                            item_names.get(work_item_id).cloned();
                                        rec.summary.active_message = message.clone();
                                        rec.summary.active_step = 0;
                                        rec.summary.active_total = 0;
                                    }
                                }
                                QueueRunEvent::ItemReferenceDescribed {
                                    work_item_id,
                                    input_idx,
                                    description,
                                    source_hash,
                                } => {
                                    // Pure metadata sync: do not force item into `Running` (Phase 0
                                    // emits `ItemStatus` while active and `ItemQueued` when done).
                                    rec.reference_descriptions.retain(|r| {
                                        !(r.work_item_id == *work_item_id
                                            && r.input_idx == *input_idx)
                                    });
                                    rec.reference_descriptions.push(RemoteReferenceDescription {
                                        work_item_id: work_item_id.clone(),
                                        input_idx: *input_idx,
                                        description: description.clone(),
                                        source_hash: source_hash.clone(),
                                    });
                                }
                                QueueRunEvent::ItemPromptExpanded {
                                    work_item_id,
                                    expanded_prompt,
                                    expanded_negative_prompt,
                                } => {
                                    // Pure metadata sync: do not leave expanded items stuck in `Running`.
                                    rec.expanded_prompts.insert(
                                        work_item_id.clone(),
                                        (expanded_prompt.clone(), expanded_negative_prompt.clone()),
                                    );
                                }
                                QueueRunEvent::ItemAudioPromptExpanded {
                                    work_item_id,
                                    expanded_prompt,
                                    expanded_negative_prompt,
                                } => {
                                    // Pure metadata sync: do not leave expanded items stuck in `Running`.
                                    rec.expanded_audio_prompts.insert(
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
                                    let is_terminal = rec
                                        .item_states
                                        .get(work_item_id)
                                        .is_some_and(WorkItemRunState::is_terminal);
                                    if !is_terminal {
                                        demote_other_running(rec, work_item_id);
                                        let st = WorkItemRunState::Running {
                                            step: *step,
                                            total: *total,
                                            message: message.clone(),
                                        };
                                        rec.item_states.insert(work_item_id.clone(), st.clone());
                                        if let Some(item) = rec
                                            .summary
                                            .items
                                            .iter_mut()
                                            .find(|i| i.item_id == *work_item_id)
                                            && !item.state.is_terminal()
                                        {
                                            item.state = st;
                                        }
                                        rec.summary.active_item_name =
                                            item_names.get(work_item_id).cloned();
                                        rec.summary.active_message = message.clone();
                                        rec.summary.active_step = *step;
                                        rec.summary.active_total = *total;
                                    }
                                }
                                QueueRunEvent::ItemDone {
                                    work_item_id,
                                    output_path,
                                    size_bytes,
                                    skipped,
                                    elapsed_ms,
                                    produced_item,
                                    upstream_items,
                                    ..
                                } => {
                                    let was_completed = matches!(
                                        rec.item_states.get(work_item_id),
                                        Some(
                                            WorkItemRunState::Completed | WorkItemRunState::Skipped
                                        )
                                    );
                                    let st = if *skipped {
                                        WorkItemRunState::Skipped
                                    } else {
                                        WorkItemRunState::Completed
                                    };
                                    rec.item_states.insert(work_item_id.clone(), st.clone());
                                    if let Some(item) = rec
                                        .summary
                                        .items
                                        .iter_mut()
                                        .find(|i| i.item_id == *work_item_id)
                                    {
                                        if !was_completed {
                                            next_seq += 1;
                                            item.finish_seq = next_seq;
                                        }
                                        item.state = st;
                                        item.output_path = Some(output_path.clone());
                                        item.elapsed_ms = Some(*elapsed_ms);
                                    }
                                    if !was_completed {
                                        rec.summary.completed_items = rec
                                            .summary
                                            .completed_items
                                            .saturating_add(1)
                                            .min(rec.summary.total_items.max(1));
                                    }
                                    rec.summary.active_message = format!("Completed {output_path}");
                                    rec.summary.active_step = 0;
                                    rec.summary.active_total = 0;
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
                                    let was_failed = matches!(
                                        rec.item_states.get(work_item_id),
                                        Some(WorkItemRunState::Failed { .. })
                                    );
                                    let st = WorkItemRunState::Failed {
                                        message: message.clone(),
                                    };
                                    rec.item_states.insert(work_item_id.clone(), st.clone());
                                    if let Some(item) = rec
                                        .summary
                                        .items
                                        .iter_mut()
                                        .find(|i| i.item_id == *work_item_id)
                                    {
                                        if !was_failed {
                                            next_seq += 1;
                                            item.finish_seq = next_seq;
                                        }
                                        item.state = st;
                                    }
                                    rec.reports.insert(work_item_id.clone(), report.clone());
                                    if !was_failed {
                                        rec.summary.failed_items += 1;
                                    }
                                    rec.summary.active_message = format!("Failed: {message}");
                                    rec.summary.active_step = 0;
                                    rec.summary.active_total = 0;
                                }
                                QueueRunEvent::ItemCancelled {
                                    work_item_id,
                                    message,
                                } => {
                                    rec.item_states
                                        .insert(work_item_id.clone(), WorkItemRunState::Cancelled);
                                    if let Some(item) = rec
                                        .summary
                                        .items
                                        .iter_mut()
                                        .find(|i| i.item_id == *work_item_id)
                                        && !item.state.is_terminal()
                                    {
                                        next_seq += 1;
                                        item.state = WorkItemRunState::Cancelled;
                                        item.finish_seq = next_seq;
                                    }
                                    rec.summary.active_message = format!("Cancelled: {message}");
                                    rec.summary.active_step = 0;
                                    rec.summary.active_total = 0;
                                }
                                QueueRunEvent::QueueFinished { completed, failed } => {
                                    for item in &mut rec.summary.items {
                                        if !item.state.is_terminal() {
                                            next_seq += 1;
                                            item.state = WorkItemRunState::Cancelled;
                                            item.finish_seq = next_seq;
                                        }
                                    }
                                    for st in rec.item_states.values_mut() {
                                        if !st.is_terminal() {
                                            *st = WorkItemRunState::Cancelled;
                                        }
                                    }
                                    let cancelled_count = rec
                                        .summary
                                        .items
                                        .iter()
                                        .filter(|i| i.state == WorkItemRunState::Cancelled)
                                        .count();
                                    rec.summary.completed_items = *completed;
                                    rec.summary.failed_items = *failed;
                                    rec.summary.phase =
                                        if *completed == 0 && *failed == 0 && cancelled_count > 0 {
                                            JobPhase::Cancelled
                                        } else if *failed > 0 && *completed == 0 {
                                            JobPhase::Failed
                                        } else {
                                            JobPhase::Completed
                                        };
                                    rec.summary.active_item_name = None;
                                    rec.summary.active_message = if cancelled_count > 0 {
                                        format!(
                                            "{completed} done, {failed} failed, {cancelled_count} cancelled"
                                        )
                                    } else {
                                        format!("{completed} done, {failed} failed")
                                    };
                                    rec.summary.active_step = 0;
                                    rec.summary.active_total = 0;
                                }
                                QueueRunEvent::QueueCancelled => {
                                    rec.summary.phase = JobPhase::Cancelled;
                                    rec.summary.active_item_name = None;
                                    rec.summary.active_message = "Cancelled".to_owned();
                                    rec.summary.active_step = 0;
                                    rec.summary.active_total = 0;
                                    for item in &mut rec.summary.items {
                                        if !item.state.is_terminal() {
                                            next_seq += 1;
                                            item.state = WorkItemRunState::Cancelled;
                                            item.finish_seq = next_seq;
                                        }
                                    }
                                    for st in rec.item_states.values_mut() {
                                        if !st.is_terminal() {
                                            *st = WorkItemRunState::Cancelled;
                                        }
                                    }
                                }
                            }
                        }
                        guard.finish_seq = next_seq;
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
        let mut dirs_to_clean = Vec::new();
        if let Ok(mut guard) = lock.lock() {
            guard.shutdown = true;
            for rec in guard.records.values() {
                rec.control.cancel_all();
                if let Some(dir) = &rec.staging_dir {
                    dirs_to_clean.push(dir.clone());
                }
            }
            cv.notify_all();
        }
        if let Some(worker) = self._worker.take() {
            let _ = worker.join();
        }
        for dir in dirs_to_clean {
            let _ = fs::remove_dir_all(dir);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn remote_llm_task_registers_in_queue_blocks_concurrent_gpu_and_supports_cancel() {
        let node = Arc::new(RwLock::new(LocalNodeSnapshot::default()));
        let coord = JobCoordinator::new(node);
        let notify_hits = Arc::new(AtomicUsize::new(0));
        let hits_cb = Arc::clone(&notify_hits);
        coord.set_notifier(move || {
            hits_cb.fetch_add(1, Ordering::Relaxed);
        });

        let guard = coord
            .begin_remote_llm_task(
                "studio-laptop".to_owned(),
                "192.168.1.44".to_owned(),
                "Orange Cat".to_owned(),
                "Sunset Portrait".to_owned(),
                "LLM",
                "Qwen3-4B.gguf".to_owned(),
                "Expanding prompt...".to_owned(),
            )
            .expect("first remote LLM task should acquire GPU slot");

        assert!(notify_hits.load(Ordering::Relaxed) >= 1);
        let snap = coord.snapshot_queue();
        assert_eq!(snap.len(), 1);
        assert_eq!(snap[0].phase, JobPhase::Running);
        assert_eq!(snap[0].owner.badge(false), "FROM: studio-laptop");
        assert_eq!(snap[0].project_name, "Orange Cat");
        assert_eq!(snap[0].items.len(), 1);
        assert_eq!(snap[0].items[0].kind_badge, "LLM");
        assert_eq!(snap[0].items[0].name, "Sunset Portrait");
        assert!(matches!(
            snap[0].items[0].state,
            WorkItemRunState::Running { .. }
        ));

        // Second concurrent LLM task must be rejected while GPU is busy.
        assert!(
            coord
                .begin_remote_llm_task(
                    "other-laptop".to_owned(),
                    "192.168.1.45".to_owned(),
                    "Other".to_owned(),
                    "Clip".to_owned(),
                    "VLM",
                    "Qwen2.5-VL".to_owned(),
                    "Describing...".to_owned(),
                )
                .is_err()
        );

        // Server-side Cancel flips the shared cancel flag and transitions cleanly to Cancelled.
        let job_id = snap[0].job_id.clone();
        let cancel_flag = guard.cancel_flag();
        assert!(!cancel_flag.load(Ordering::Relaxed));
        assert!(coord.cancel_job(&job_id));
        assert!(cancel_flag.load(Ordering::Relaxed));
        guard.finish_err("cancelled");

        let snap_after_cancel = coord.snapshot_queue();
        assert_eq!(snap_after_cancel[0].phase, JobPhase::Cancelled);
        assert_eq!(
            snap_after_cancel[0].items[0].state,
            WorkItemRunState::Cancelled
        );
        assert!(snap_after_cancel[0].items[0].finish_seq > 0);

        // Next remote LLM task can run immediately and completes into COMPLETED.
        let guard2 = coord
            .begin_remote_llm_task(
                "studio-laptop".to_owned(),
                "192.168.1.44".to_owned(),
                "Orange Cat".to_owned(),
                "Warm Clip (ref #1)".to_owned(),
                "VLM",
                "Qwen2.5-VL-7B".to_owned(),
                "Describing reference #1...".to_owned(),
            )
            .expect("GPU slot should be free after previous LLM task finished");
        guard2.finish_ok("Described reference #1");

        let snap_done = coord.snapshot_queue();
        assert_eq!(snap_done.len(), 2);
        assert_eq!(snap_done[1].phase, JobPhase::Completed);
        assert_eq!(snap_done[1].completed_items, 1);
        assert_eq!(snap_done[1].items[0].state, WorkItemRunState::Completed);
        assert!(snap_done[1].items[0].elapsed_ms.is_some());

        coord.clear_finished();
        assert!(coord.snapshot_queue().is_empty());
    }

    #[test]
    fn coordinator_cancel_job_item_cancels_single_queued_item_without_aborting_batch() {
        let node = Arc::new(RwLock::new(LocalNodeSnapshot::default()));
        let coord = JobCoordinator::new(node);
        // Hold the GPU slot with a synthetic remote LLM task so the queued multi-item job
        // stays in `JobPhase::Queued` while we test per-item cancellation.
        let _guard = coord
            .begin_remote_llm_task(
                "client".to_owned(),
                "127.0.0.1".to_owned(),
                "Proj".to_owned(),
                "Hold".to_owned(),
                "LLM",
                "test".to_owned(),
                "Busy...".to_owned(),
            )
            .expect("hold GPU slot");

        let mut wi1 = crate::project::WorkItem::new_video("vid-1", "Clip 1");
        wi1.adapter = crate::project::ModelAdapter::Mock;
        let mut wi2 = crate::project::WorkItem::new_video("vid-2", "Clip 2");
        wi2.adapter = crate::project::ModelAdapter::Mock;
        let steps = crate::queue::plan_execution(
            &[wi1, wi2],
            &["vid-1".to_owned(), "vid-2".to_owned()],
            true,
        )
        .unwrap();

        let (job_id, _cancel) = coord.enqueue_local(
            PathBuf::from("/tmp/ligma-coord-item-cancel"),
            "Batch".to_owned(),
            SystemConfig::default(),
            steps,
            |_| {},
        );

        assert!(coord.cancel_job_item(&job_id, "vid-1"));
        let snap = coord.snapshot_queue();
        let job = snap
            .iter()
            .find(|j| j.job_id == job_id)
            .expect("job present");
        assert_eq!(job.phase, JobPhase::Queued);
        assert_eq!(job.items[0].state, WorkItemRunState::Cancelled);
        assert_eq!(job.items[1].state, WorkItemRunState::Queued);

        // Cancelling the final remaining item while queued cancels the entire queued job.
        assert!(coord.cancel_job_item(&job_id, "vid-2"));
        let snap2 = coord.snapshot_queue();
        let job2 = snap2
            .iter()
            .find(|j| j.job_id == job_id)
            .expect("job present");
        assert_eq!(job2.phase, JobPhase::Cancelled);
    }

    #[test]
    fn coordinator_multi_image_and_all_cancelled_batch_counts_stay_accurate() {
        let dir = std::env::temp_dir().join(format!("ligma-coord-counts-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut handle = crate::project::Project::create(&dir, "Coord Counts").unwrap();
        handle.project.system.python_bin = "python3".to_owned();
        handle.project.system.skip_existing_outputs = false;

        let mut wi1 = crate::project::WorkItem::new_image("img-1", "Shot 1");
        wi1.adapter = crate::project::ModelAdapter::Mock;
        wi1.model_id = "mock/flux2".to_owned();
        wi1.tuning.steps = 2;
        wi1.tuning.width = 32;
        wi1.tuning.height = 32;
        wi1.tuning.num_images_per_prompt = 2;
        wi1.output_path = "outputs/shot1.png".to_owned();

        let mut wi2 = crate::project::WorkItem::new_image("img-2", "Shot 2");
        wi2.adapter = crate::project::ModelAdapter::Mock;
        wi2.model_id = "mock/flux2".to_owned();
        wi2.tuning.steps = 2;
        wi2.tuning.width = 32;
        wi2.tuning.height = 32;
        wi2.output_path = "outputs/shot2.png".to_owned();

        let steps = crate::queue::plan_execution(
            &[wi1, wi2],
            &["img-1".to_owned(), "img-2".to_owned()],
            true,
        )
        .unwrap();

        let node = Arc::new(RwLock::new(LocalNodeSnapshot::default()));
        let coord = JobCoordinator::new(node);
        let done_flag = Arc::new(AtomicBool::new(false));
        let done_cb = Arc::clone(&done_flag);
        let max_running = Arc::new(AtomicUsize::new(0));
        let max_running_cb = Arc::clone(&max_running);
        let coord_cb = Arc::clone(&coord);

        let (job_id, _cancel) = coord.enqueue_local(
            dir.clone(),
            "Coord Counts".to_owned(),
            handle.project.system.clone(),
            steps,
            move |ev| {
                if let Some(job) = coord_cb
                    .snapshot_queue()
                    .into_iter()
                    .find(|j| j.job_id.starts_with("local-"))
                {
                    let running_now = job
                        .items
                        .iter()
                        .filter(|i| matches!(i.state, WorkItemRunState::Running { .. }))
                        .count();
                    max_running_cb.fetch_max(running_now, Ordering::Relaxed);
                }
                if matches!(ev, QueueRunEvent::QueueFinished { .. }) {
                    done_cb.store(true, Ordering::Release);
                }
            },
        );

        let deadline = Instant::now() + std::time::Duration::from_secs(30);
        while !done_flag.load(Ordering::Acquire) && Instant::now() < deadline {
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert!(done_flag.load(Ordering::Acquire), "local batch must finish");
        assert!(
            max_running.load(Ordering::Relaxed) <= 1,
            "at most 1 item may ever be Running simultaneously in a coordinator job"
        );

        let snap = coord.snapshot_queue();
        let job = snap.iter().find(|j| j.job_id == job_id).unwrap();
        assert_eq!(job.phase, JobPhase::Completed);
        assert_eq!(job.total_items, 2);
        assert_eq!(job.completed_items, 2);
        assert_eq!(job.failed_items, 0);

        let _ = fs::remove_dir_all(&dir);
    }
}
