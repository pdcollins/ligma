//! Shared local + remote `JobCoordinator` serializing GPU execution across local UI runs,
//! remote LAN job submissions, and on-demand Vision I2T / prompt expansion requests.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::thread::JoinHandle;

use crate::bundle::JobBundleSpec;
use crate::network::protocol::{
    JOB_SEQ, JobOwner, JobPhase, LocalNodeSnapshot, QueuedJobItemSummary, QueuedJobSummary,
    RemoteJobStatus, RemoteOutputMeta, RemoteReferenceDescription,
};
use crate::project::SystemConfig;
use crate::queue::{PlannedStep, WorkItemRunState};
use crate::worker::{self, QueueRunEvent};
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
    finish_seq: u64,
    shutdown: bool,
}

type QueueNotifyFn = Arc<Mutex<Option<Box<dyn Fn() + Send + Sync>>>>;

/// Thread-safe unified execution queue that serializes BOTH local user jobs and incoming
/// remote LAN client jobs onto one GPU execution loop so models never collide in VRAM.
pub struct JobCoordinator {
    inner: Arc<(Mutex<CoordinatorInner>, Condvar)>,
    notify: QueueNotifyFn,
    /// Serializes on-demand remote LLM calls (`/api/v1/vision-describe` & `/api/v1/expand-prompt`)
    /// so concurrent LAN requests never collide in GPU VRAM.
    llm_gpu_mutex: Arc<Mutex<()>>,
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
            llm_gpu_mutex: Arc::new(Mutex::new(())),
            _worker: handle,
        })
    }

    /// Acquires exclusive GPU access for an on-demand remote LLM call if no queued job is active.
    pub fn try_lock_llm_gpu(&self) -> Result<std::sync::MutexGuard<'_, ()>, &'static str> {
        let Ok(guard) = self.llm_gpu_mutex.try_lock() else {
            return Err("Server GPU is busy running another LLM request; retry shortly.");
        };
        if self.has_active_job() {
            return Err(
                "Server GPU is busy running a queued job; wait for it to finish or cancel it first.",
            );
        }
        Ok(guard)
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
            let mut next_seq = guard.finish_seq;
            if let Some(rec) = guard.records.get_mut(job_id) {
                found = true;
                rec.cancel.store(true, Ordering::Relaxed);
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
                    if let Ok(mut guard) = lock.lock() {
                        let mut next_seq = guard.finish_seq;
                        if let Some(rec) = guard.records.get_mut(&job_id) {
                            match &ev {
                                QueueRunEvent::BatchQueued { .. } => {}
                                QueueRunEvent::ItemStarted { work_item_id } => {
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
                                    {
                                        item.state = st;
                                    }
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
                                    {
                                        item.state = st;
                                    }
                                    rec.summary.active_item_name =
                                        item_names.get(work_item_id).cloned();
                                    rec.summary.active_message = message.clone();
                                    rec.summary.active_step = 0;
                                    rec.summary.active_total = 0;
                                }
                                QueueRunEvent::ItemReferenceDescribed {
                                    work_item_id,
                                    input_idx,
                                    description,
                                    source_hash,
                                } => {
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
                                    let msg = format!("Described reference #{}", input_idx + 1);
                                    if let Some(item) = rec
                                        .summary
                                        .items
                                        .iter_mut()
                                        .find(|i| i.item_id == *work_item_id)
                                    {
                                        item.state = WorkItemRunState::Running {
                                            step: 0,
                                            total: 0,
                                            message: msg.clone(),
                                        };
                                    }
                                    rec.summary.active_item_name =
                                        item_names.get(work_item_id).cloned();
                                    rec.summary.active_message = msg;
                                    rec.summary.active_step = 0;
                                    rec.summary.active_total = 0;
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
                                    if let Some(item) = rec
                                        .summary
                                        .items
                                        .iter_mut()
                                        .find(|i| i.item_id == *work_item_id)
                                    {
                                        item.state = WorkItemRunState::Running {
                                            step: 0,
                                            total: 0,
                                            message: "Expanded prompt".to_owned(),
                                        };
                                    }
                                    rec.summary.active_step = 0;
                                    rec.summary.active_total = 0;
                                }
                                QueueRunEvent::ItemAudioPromptExpanded {
                                    work_item_id,
                                    expanded_prompt,
                                    expanded_negative_prompt,
                                } => {
                                    rec.expanded_audio_prompts.insert(
                                        work_item_id.clone(),
                                        (expanded_prompt.clone(), expanded_negative_prompt.clone()),
                                    );
                                    if let Some(item) = rec
                                        .summary
                                        .items
                                        .iter_mut()
                                        .find(|i| i.item_id == *work_item_id)
                                    {
                                        item.state = WorkItemRunState::Running {
                                            step: 0,
                                            total: 0,
                                            message: "Expanded audio prompt".to_owned(),
                                        };
                                    }
                                    rec.summary.active_step = 0;
                                    rec.summary.active_total = 0;
                                }
                                QueueRunEvent::ItemProgress {
                                    work_item_id,
                                    step,
                                    total,
                                    message,
                                } => {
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
                                    {
                                        item.state = st;
                                    }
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
                                    ..
                                } => {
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
                                        next_seq += 1;
                                        item.state = st;
                                        item.output_path = Some(output_path.clone());
                                        item.elapsed_ms = Some(*elapsed_ms);
                                        item.finish_seq = next_seq;
                                    }
                                    rec.summary.completed_items += 1;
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
                                        next_seq += 1;
                                        item.state = st;
                                        item.finish_seq = next_seq;
                                    }
                                    rec.reports.insert(work_item_id.clone(), report.clone());
                                    rec.summary.failed_items += 1;
                                    rec.summary.active_message = format!("Failed: {message}");
                                    rec.summary.active_step = 0;
                                    rec.summary.active_total = 0;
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
                rec.cancel.store(true, Ordering::Relaxed);
                if let Some(dir) = &rec.staging_dir {
                    dirs_to_clean.push(dir.clone());
                }
            }
            cv.notify_all();
        }
        for dir in dirs_to_clean {
            let _ = fs::remove_dir_all(dir);
        }
    }
}
