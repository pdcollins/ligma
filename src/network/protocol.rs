//! Wire DTOs for LAN server info, UDP discovery beacons, remote LLM RPCs, and pending jobs.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::deps::DependencyReport;
use crate::hardware::{HardwareProfile, HardwareTier};
use crate::hf::cache::CachedModel;
use crate::network::lan_diag::{default_server_id, local_hostname};
use crate::project::WorkItem;
use crate::queue::{PlannedStep, WorkItemRunState};
use crate::workspace::ExecutionReport;

pub const DISCOVERY_MAGIC: &[u8] = b"LIGMA_DISCOVER_V1";
pub(crate) static JOB_SEQ: AtomicU64 = AtomicU64::new(1);
static PENDING_JOB_LOCK: Mutex<()> = Mutex::new(());
static PENDING_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum JobOwner {
    #[default]
    Local,
    Remote {
        client_name: String,
        client_addr: String,
    },
}

impl JobOwner {
    pub fn badge(&self, is_client_remote: bool) -> String {
        match self {
            JobOwner::Local => "LOCAL".to_owned(),
            JobOwner::Remote { client_name, .. } => {
                if is_client_remote {
                    format!("SERVER: {client_name}")
                } else {
                    format!("FROM: {client_name}")
                }
            }
        }
    }

    pub fn is_remote(&self) -> bool {
        matches!(self, JobOwner::Remote { .. })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JobPhase {
    #[default]
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

impl JobPhase {
    pub fn is_active(self) -> bool {
        matches!(self, JobPhase::Queued | JobPhase::Running)
    }
}

/// Per-work-item execution state preserved inside a `QueuedJobSummary` so the Working Queue
/// displays every individual item across `In Progress`, `Queued`, and `Completed` instead of
/// collapsing an entire batch into a single summary card.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedJobItemSummary {
    pub item_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_work_item_id: Option<String>,
    #[serde(default)]
    pub is_variation: bool,
    pub name: String,
    pub kind_badge: String,
    pub subtitle: String,
    pub state: WorkItemRunState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub elapsed_ms: Option<u64>,
    #[serde(default)]
    pub finish_seq: u64,
    #[serde(default)]
    pub dismissed: bool,
}

impl QueuedJobItemSummary {
    /// Builds initial `Queued` item summaries in execution order from planned steps,
    /// formatting multi-variation steps as `"<name> (var k/n)"` and auto-planned upstream
    /// dependency steps as `"<name> (upstream)"`.
    pub fn from_planned_steps(steps: &[PlannedStep]) -> Vec<Self> {
        let mut var_totals: BTreeMap<&str, usize> = BTreeMap::new();
        for step in steps {
            if let Some(base_id) = step.variation_of.as_deref() {
                *var_totals.entry(base_id).or_insert(0) += 1;
            }
        }
        let mut var_seen: BTreeMap<&str, usize> = BTreeMap::new();
        steps
            .iter()
            .map(|step| {
                let is_variation = step.variation_of.is_some();
                let source_work_item_id = step
                    .source_work_item_id
                    .clone()
                    .or_else(|| step.variation_of.clone())
                    .or_else(|| (!step.item.id.contains("::dep::")).then(|| step.item.id.clone()));
                let name = if let Some(base_id) = step.variation_of.as_deref() {
                    let idx = var_seen.entry(base_id).or_insert(0);
                    *idx += 1;
                    let total = var_totals.get(base_id).copied().unwrap_or(1);
                    format!("{} (var {idx}/{total})", step.item.name)
                } else if step.item.id.contains("::dep::") {
                    format!("{} (upstream)", step.item.name)
                } else {
                    step.item.name.clone()
                };
                Self {
                    item_id: step.item.id.clone(),
                    source_work_item_id,
                    is_variation,
                    name,
                    kind_badge: step.item.badge().to_owned(),
                    subtitle: step.item.queue_summary_subtitle(),
                    state: WorkItemRunState::Queued,
                    output_path: None,
                    elapsed_ms: None,
                    finish_seq: 0,
                    dismissed: false,
                }
            })
            .collect()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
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
    #[serde(default)]
    pub items: Vec<QueuedJobItemSummary>,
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

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RemoteReferenceDescription {
    pub work_item_id: String,
    pub input_idx: usize,
    pub description: String,
    #[serde(default)]
    pub source_hash: Option<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RemoteJobStatus {
    pub summary: QueuedJobSummary,
    pub item_states: BTreeMap<String, WorkItemRunState>,
    #[serde(default)]
    pub reference_descriptions: Vec<RemoteReferenceDescription>,
    pub expanded_prompts: BTreeMap<String, (String, Option<String>)>,
    #[serde(default)]
    pub expanded_audio_prompts: BTreeMap<String, (String, Option<String>)>,
    pub reports: BTreeMap<String, ExecutionReport>,
    pub outputs: Vec<RemoteOutputMeta>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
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
    /// Shared bearer secret required on `/api/v1/*` requests when non-empty.
    pub auth_token: Option<String>,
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
            auth_token: None,
        }
    }
}

#[derive(Serialize, Deserialize)]
pub(crate) struct RemoteVisionDescribeRequest {
    pub(crate) vision_llm: crate::project::VisionLlmConfig,
    pub(crate) adapter: crate::project::ModelAdapter,
    #[serde(default)]
    pub(crate) model_id: String,
    pub(crate) ref_idx: usize,
    pub(crate) role_label: String,
    pub(crate) image_ext: String,
    pub(crate) image_b64: String,
    #[serde(default)]
    pub(crate) client_name: String,
    #[serde(default)]
    pub(crate) project_name: String,
    #[serde(default)]
    pub(crate) work_item_name: String,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct RemoteVisionDescribeResponse {
    pub(crate) ok: bool,
    pub(crate) description: Option<String>,
    pub(crate) summary: Option<String>,
    pub(crate) details: Option<String>,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct RemoteExpandPromptRequest {
    pub(crate) local_llm: crate::project::LocalLlmConfig,
    pub(crate) item: crate::project::WorkItem,
    #[serde(default)]
    pub(crate) is_audio: bool,
    #[serde(default)]
    pub(crate) client_name: String,
    #[serde(default)]
    pub(crate) project_name: String,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct RemoteExpandPromptResponse {
    pub(crate) ok: bool,
    pub(crate) prompt: Option<String>,
    pub(crate) negative_prompt: Option<String>,
    pub(crate) summary: Option<String>,
    pub(crate) details: Option<String>,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct RemoteStoryCharacterRequest {
    pub(crate) local_llm: crate::project::LocalLlmConfig,
    pub(crate) story: crate::project::StoryConfig,
    #[serde(default)]
    pub(crate) story_name: String,
    #[serde(default)]
    pub(crate) client_name: String,
    #[serde(default)]
    pub(crate) project_name: String,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct RemoteStoryCharacterResponse {
    pub(crate) ok: bool,
    pub(crate) synthesis: Option<crate::project::StoryCharacterSynthesis>,
    pub(crate) summary: Option<String>,
    pub(crate) details: Option<String>,
}

#[derive(Deserialize)]
pub(crate) struct SubmitJobResponse {
    pub(crate) job_id: String,
}

pub const PENDING_REMOTE_JOB_FILE: &str = ".ligma-remote-job.json";

/// Persisted handle to an in-flight (or completed, awaiting download) remote LAN server job.
/// Stored in `<project_root>/.ligma-remote-job.json` so the client can automatically re-attach
/// after sleep, network drops, or an app restart without losing long-running video renders.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PendingRemoteJob {
    pub job_id: String,
    #[serde(default)]
    pub server_id: String,
    pub server_name: String,
    pub host: String,
    pub port: u16,
    #[serde(default)]
    pub auth_token: Option<String>,
    pub project_name: String,
    pub steps: Vec<PlannedStep>,
    #[serde(default)]
    pub downloaded_keys: Vec<String>,
    /// Maps completed remote step IDs -> retained local project-relative paths on the client
    /// so downstream chained steps archive the exact downloaded file (even across restarts).
    #[serde(default)]
    pub downloaded_local_paths: BTreeMap<String, String>,
    /// Optional Outputs virtual folder ID frozen at queue submission time so outputs land
    /// in the chosen folder even after app restart / job re-attach.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target_output_folder_id: Option<String>,
    #[serde(default)]
    pub submitted_at_unix: u64,
}

pub fn pending_remote_job_path(project_root: &Path) -> PathBuf {
    project_root.join(PENDING_REMOTE_JOB_FILE)
}

fn read_pending_remote_jobs_unlocked(project_root: &Path) -> Vec<PendingRemoteJob> {
    let Ok(raw) = fs::read_to_string(pending_remote_job_path(project_root)) else {
        return Vec::new();
    };
    if let Ok(list) = serde_json::from_str::<Vec<PendingRemoteJob>>(&raw) {
        return list;
    }
    if let Ok(single) = serde_json::from_str::<PendingRemoteJob>(&raw) {
        return vec![single];
    }
    Vec::new()
}

fn write_pending_remote_jobs_unlocked(
    project_root: &Path,
    jobs: &[PendingRemoteJob],
) -> io::Result<()> {
    let path = pending_remote_job_path(project_root);
    if jobs.is_empty() {
        let _ = fs::remove_file(&path);
        return Ok(());
    }
    let seq = PENDING_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = project_root.join(format!(
        ".ligma-remote-job-{}-{seq}.tmp",
        std::process::id()
    ));
    let bytes = serde_json::to_vec_pretty(jobs)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    crate::config::write_private_file(&tmp, &bytes)?;
    if let Err(err) = fs::rename(&tmp, &path) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

/// Loads all persisted in-flight or undownloaded remote LAN jobs for `project_root`
/// (backwards-compatible with legacy single-object `.ligma-remote-job.json` files).
pub fn load_pending_remote_jobs(project_root: &Path) -> Vec<PendingRemoteJob> {
    let _guard = PENDING_JOB_LOCK.lock().ok();
    read_pending_remote_jobs_unlocked(project_root)
}

/// Inserts or updates a remote LAN job record in `.ligma-remote-job.json` without
/// clobbering other active or undownloaded remote jobs for the same project.
pub fn upsert_pending_remote_job(project_root: &Path, job: &PendingRemoteJob) -> io::Result<()> {
    let _guard = PENDING_JOB_LOCK.lock().ok();
    let mut jobs = read_pending_remote_jobs_unlocked(project_root);
    if let Some(existing) = jobs.iter_mut().find(|j| j.job_id == job.job_id) {
        *existing = job.clone();
    } else {
        jobs.push(job.clone());
    }
    write_pending_remote_jobs_unlocked(project_root, &jobs)
}

/// Removes a single finished remote LAN job record from `.ligma-remote-job.json` (deleting
/// the file once no pending remote jobs remain).
pub fn remove_pending_remote_job(project_root: &Path, job_id: &str) {
    let _guard = PENDING_JOB_LOCK.lock().ok();
    let mut jobs = read_pending_remote_jobs_unlocked(project_root);
    let before = jobs.len();
    jobs.retain(|j| j.job_id != job_id);
    if jobs.len() != before {
        let _ = write_pending_remote_jobs_unlocked(project_root, &jobs);
    }
}

#[cfg(test)]
pub fn load_pending_remote_job(project_root: &Path) -> Option<PendingRemoteJob> {
    load_pending_remote_jobs(project_root).into_iter().next()
}

#[cfg(test)]
pub fn save_pending_remote_job(project_root: &Path, job: &PendingRemoteJob) -> io::Result<()> {
    upsert_pending_remote_job(project_root, job)
}
