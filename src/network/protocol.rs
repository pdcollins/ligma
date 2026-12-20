//! Wire DTOs for LAN server info, UDP discovery beacons, remote LLM RPCs, and pending jobs.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicU64;

use crate::deps::DependencyReport;
use crate::hardware::{HardwareProfile, HardwareTier};
use crate::hf::cache::CachedModel;
use crate::network::lan_diag::{default_server_id, local_hostname};
use crate::project::WorkItem;
use crate::queue::{PlannedStep, WorkItemRunState};
use crate::workspace::ExecutionReport;

pub const DISCOVERY_MAGIC: &[u8] = b"LIGMA_DISCOVER_V1";
pub(crate) static JOB_SEQ: AtomicU64 = AtomicU64::new(1);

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
    #[serde(default)]
    pub expanded_audio_prompts: BTreeMap<String, (String, Option<String>)>,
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
    pub(crate) ref_idx: usize,
    pub(crate) role_label: String,
    pub(crate) image_ext: String,
    pub(crate) image_b64: String,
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
}

#[derive(Serialize, Deserialize)]
pub(crate) struct RemoteExpandPromptResponse {
    pub(crate) ok: bool,
    pub(crate) prompt: Option<String>,
    pub(crate) negative_prompt: Option<String>,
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
    #[serde(default)]
    pub submitted_at_unix: u64,
}

pub fn pending_remote_job_path(project_root: &Path) -> PathBuf {
    project_root.join(PENDING_REMOTE_JOB_FILE)
}

pub fn load_pending_remote_job(project_root: &Path) -> Option<PendingRemoteJob> {
    let raw = fs::read_to_string(pending_remote_job_path(project_root)).ok()?;
    serde_json::from_str(&raw).ok()
}

pub fn save_pending_remote_job(project_root: &Path, job: &PendingRemoteJob) -> io::Result<()> {
    let path = pending_remote_job_path(project_root);
    let tmp = project_root.join(format!(".ligma-remote-job-{}.tmp", std::process::id()));
    let bytes = serde_json::to_vec_pretty(job)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    fs::write(&tmp, &bytes)?;
    fs::rename(&tmp, &path)
}

pub fn clear_pending_remote_job(project_root: &Path) {
    let _ = fs::remove_file(pending_remote_job_path(project_root));
}
