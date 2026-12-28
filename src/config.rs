//! Persistent non-project application configuration (`AppConfig`).
//! Stores UI preferences, linked projects, and LAN server bearer tokens with owner-only
//! (`0600`) file permissions on Unix; Hugging Face tokens remain in the OS keychain.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::hf::cache::ModelCategory;

pub const CONFIG_SCHEMA_VERSION: u32 = 1;
pub const DEFAULT_SERVER_PORT: u16 = 47820;
pub const DEFAULT_DISCOVERY_PORT: u16 = 47821;

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LinkedProject {
    pub name: String,
    pub path: PathBuf,
}

fn default_server_port() -> u16 {
    DEFAULT_SERVER_PORT
}

fn default_discovery_port() -> u16 {
    DEFAULT_DISCOVERY_PORT
}

/// Persisted LAN execution server configuration (off by default; retained across restarts).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ServerConfig {
    pub enabled: bool,
    #[serde(default = "default_server_port")]
    pub port: u16,
    #[serde(default = "default_discovery_port")]
    pub discovery_port: u16,
    pub server_name: String,
    /// Shared secret bearer token required on all LAN HTTP `/api/v1/*` requests.
    /// Auto-generated on first server start if empty.
    #[serde(default)]
    pub auth_token: String,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            port: DEFAULT_SERVER_PORT,
            discovery_port: DEFAULT_DISCOVERY_PORT,
            server_name: String::new(),
            auth_token: String::new(),
        }
    }
}

/// A LAN `ligma` server saved by the user for remote project execution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RememberedServer {
    pub id: String,
    pub name: String,
    pub host: String,
    #[serde(default = "default_server_port")]
    pub port: u16,
    pub last_gpu_summary: String,
    #[serde(default)]
    pub auth_token: Option<String>,
}

impl Default for RememberedServer {
    fn default() -> Self {
        Self {
            id: String::new(),
            name: String::new(),
            host: String::new(),
            port: DEFAULT_SERVER_PORT,
            last_gpu_summary: String::new(),
            auth_token: None,
        }
    }
}

/// Fills `buf` with cryptographically strong random bytes from the OS CSPRNG.
pub fn fill_crypto_random_bytes(buf: &mut [u8]) {
    #[cfg(unix)]
    {
        use std::io::Read;
        if let Ok(mut f) = fs::File::open("/dev/urandom")
            && f.read_exact(buf).is_ok()
        {
            return;
        }
    }
    // Cross-platform OS-seeded fallback (`RandomState::new()` draws from OS entropy on
    // Windows `BCryptGenRandom`, macOS `arc4random`, and Linux `getrandom`).
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};
    use std::time::{SystemTime, UNIX_EPOCH};

    let mut offset = 0usize;
    let mut counter = 0u64;
    while offset < buf.len() {
        let mut h = RandomState::new().build_hasher();
        h.write_u64(counter);
        h.write_u32(std::process::id());
        if let Ok(d) = SystemTime::now().duration_since(UNIX_EPOCH) {
            h.write_u128(d.as_nanos());
        }
        let chunk = h.finish().to_le_bytes();
        let take = (buf.len() - offset).min(chunk.len());
        buf[offset..offset + take].copy_from_slice(&chunk[..take]);
        offset += take;
        counter = counter.wrapping_add(1);
    }
}

/// Generates a 256-bit random hex pairing token for LAN server bearer authentication.
pub fn generate_lan_auth_token() -> String {
    let mut bytes = [0u8; 32];
    fill_crypto_random_bytes(&mut bytes);
    let mut out = String::with_capacity(64);
    for b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Constant-time byte slice equality check for comparing authentication tokens.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let max_len = a.len().max(b.len());
    let mut diff: usize = a.len() ^ b.len();
    for i in 0..max_len {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(x ^ y);
    }
    std::hint::black_box(diff) == 0
}

/// Cross-platform user home directory (`HOME` on Unix/macOS, `USERPROFILE` on Windows).
pub fn user_home_dir() -> Option<PathBuf> {
    if let Some(home) = std::env::var_os("HOME")
        && !home.is_empty()
    {
        return Some(PathBuf::from(home));
    }
    if let Some(profile) = std::env::var_os("USERPROFILE")
        && !profile.is_empty()
    {
        return Some(PathBuf::from(profile));
    }
    None
}

impl RememberedServer {
    pub fn address(&self) -> String {
        format!("{}:{}", self.host, self.port)
    }

    pub fn display_name(&self) -> String {
        if !self.name.trim().is_empty() {
            self.name.clone()
        } else {
            self.address()
        }
    }
}

fn default_true() -> bool {
    true
}

fn default_autosave_interval_secs() -> u64 {
    30
}

fn default_audio_volume_pct() -> u8 {
    100
}

/// Default behavior when restoring a work item from a retained output snapshot.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RestoreBehavior {
    #[default]
    Ask,
    EntireChain,
    SingleItem,
}

impl RestoreBehavior {
    pub fn label(self) -> &'static str {
        match self {
            RestoreBehavior::Ask => "Ask every time",
            RestoreBehavior::EntireChain => "Restore Entire Chain",
            RestoreBehavior::SingleItem => "Restore Single Work Item",
        }
    }
}

/// Controls how newly queued work items are handled while a queue run is already active.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueueBehavior {
    /// Wait until the user clicks Run Queue again after the active batch completes.
    /// Allows grouping items by model for maximum pipeline reuse and single-pass LLM expansion.
    #[default]
    Batching,
    /// Automatically pick up and generate items added after a queue was started as soon as the
    /// active run finishes. Pipelines cannot be reused across the boundary between runs.
    Continuous,
}

impl QueueBehavior {
    pub fn label(self) -> &'static str {
        match self {
            QueueBehavior::Batching => "Batching (Default)",
            QueueBehavior::Continuous => "Continuous",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AppConfig {
    pub schema_version: u32,
    pub dark_mode: bool,
    #[serde(default = "default_true")]
    pub enable_tooltips: bool,
    #[serde(default = "default_true")]
    pub preview_enabled: bool,
    #[serde(default = "default_true")]
    pub preview_video_loop: bool,
    #[serde(default = "default_audio_volume_pct")]
    pub preview_audio_volume_pct: u8,
    #[serde(default)]
    pub preview_audio_muted: bool,
    #[serde(default = "default_true")]
    pub confirm_delete_asset: bool,
    #[serde(default = "default_true")]
    pub confirm_delete_output: bool,
    #[serde(default = "default_true")]
    pub confirm_model_change_reset: bool,
    #[serde(default)]
    pub has_completed_tour: bool,
    #[serde(default)]
    pub restore_behavior: RestoreBehavior,
    #[serde(default)]
    pub queue_behavior: QueueBehavior,
    #[serde(default = "default_true")]
    pub autosave_enabled: bool,
    #[serde(default = "default_autosave_interval_secs")]
    pub autosave_interval_secs: u64,
    pub linked_projects: Vec<LinkedProject>,
    pub last_project_path: Option<PathBuf>,
    pub hf_cache_dir: Option<PathBuf>,
    pub model_categories: BTreeMap<String, ModelCategory>,
    pub server: ServerConfig,
    pub remembered_servers: Vec<RememberedServer>,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            schema_version: CONFIG_SCHEMA_VERSION,
            dark_mode: true,
            enable_tooltips: true,
            preview_enabled: true,
            preview_video_loop: true,
            preview_audio_volume_pct: 100,
            preview_audio_muted: false,
            confirm_delete_asset: true,
            confirm_delete_output: true,
            confirm_model_change_reset: true,
            has_completed_tour: false,
            restore_behavior: RestoreBehavior::Ask,
            queue_behavior: QueueBehavior::Batching,
            autosave_enabled: true,
            autosave_interval_secs: default_autosave_interval_secs(),
            linked_projects: Vec::new(),
            last_project_path: None,
            hf_cache_dir: None,
            model_categories: BTreeMap::new(),
            server: ServerConfig::default(),
            remembered_servers: Vec::new(),
        }
    }
}

impl AppConfig {
    /// Adds or updates a remembered LAN server (matched by `id` or `host:port`).
    pub fn upsert_remembered_server(&mut self, server: RememberedServer) {
        if let Some(existing) = self.remembered_servers.iter_mut().find(|s| {
            (!server.id.is_empty() && s.id == server.id)
                || (s.host.eq_ignore_ascii_case(&server.host) && s.port == server.port)
        }) {
            *existing = server;
        } else {
            self.remembered_servers.push(server);
        }
    }

    /// Removes a remembered server by `id`.
    pub fn forget_server(&mut self, id: &str) {
        self.remembered_servers.retain(|s| s.id != id);
    }

    /// Adds or promotes `path` to the front of `linked_projects` (deduplicated by path).
    pub fn link_project(&mut self, name: String, path: PathBuf) {
        self.linked_projects.retain(|p| p.path != path);
        self.linked_projects.insert(0, LinkedProject { name, path });
    }

    /// Removes `path` from `linked_projects` and clears `last_project_path` if it matches.
    pub fn unlink_project(&mut self, path: &Path) {
        self.linked_projects.retain(|p| p.path != path);
        if self.last_project_path.as_deref() == Some(path) {
            self.last_project_path = None;
        }
    }
}

#[derive(Debug)]
pub enum ConfigError {
    Io(io::Error),
    Parse(serde_json::Error),
}

impl fmt::Display for ConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ConfigError::Io(e) => write!(f, "config I/O error: {e}"),
            ConfigError::Parse(e) => write!(f, "config JSON error: {e}"),
        }
    }
}

impl std::error::Error for ConfigError {}

impl From<io::Error> for ConfigError {
    fn from(err: io::Error) -> Self {
        ConfigError::Io(err)
    }
}

impl From<serde_json::Error> for ConfigError {
    fn from(err: serde_json::Error) -> Self {
        ConfigError::Parse(err)
    }
}

/// Resolves the default OS-appropriate path to `config.json`.
///
/// Under `cfg(test)`, always redirects into the OS temporary directory so unit tests can never
/// read from or overwrite the user's real `config.json`.
pub fn default_config_path() -> PathBuf {
    #[cfg(test)]
    {
        std::env::temp_dir().join(format!("ligma-test-config-{}.json", std::process::id()))
    }

    #[cfg(all(not(test), target_os = "macos"))]
    {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("ligma")
                .join("config.json");
        }
    }

    #[cfg(all(not(test), target_os = "linux"))]
    {
        if let Some(xdg) = std::env::var_os("XDG_CONFIG_HOME")
            && !xdg.is_empty()
        {
            return PathBuf::from(xdg).join("ligma").join("config.json");
        }
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home)
                .join(".config")
                .join("ligma")
                .join("config.json");
        }
    }

    #[cfg(all(not(test), target_os = "windows"))]
    {
        if let Some(appdata) = std::env::var_os("APPDATA")
            && !appdata.is_empty()
        {
            return PathBuf::from(appdata).join("ligma").join("config.json");
        }
        if let Some(profile) = std::env::var_os("USERPROFILE")
            && !profile.is_empty()
        {
            return PathBuf::from(profile)
                .join(".config")
                .join("ligma")
                .join("config.json");
        }
    }

    #[cfg(not(test))]
    PathBuf::from("ligma-config.json")
}

/// Loads `AppConfig` from `path`. Missing files return `AppConfig::default()`.
pub fn load_from(path: &Path) -> Result<AppConfig, ConfigError> {
    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(AppConfig::default()),
        Err(e) => return Err(ConfigError::Io(e)),
    };
    let mut cfg: AppConfig = serde_json::from_str(&raw)?;
    if cfg.schema_version == 0 {
        cfg.schema_version = CONFIG_SCHEMA_VERSION;
    }
    Ok(cfg)
}

/// Atomically writes `cfg` to `path` via a sibling temp file + rename.
pub fn save_to(path: &Path, cfg: &AppConfig) -> Result<(), ConfigError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    let json = serde_json::to_string_pretty(cfg)?;
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("config.json");
    let tmp_path = path.with_file_name(format!(".{file_name}.tmp.{pid}.{seq}"));
    write_private_file(&tmp_path, json.as_bytes())?;
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(ConfigError::Io(err));
    }
    Ok(())
}

/// Writes `bytes` to `path` with owner-only (`0600`) permissions on Unix.
pub(crate) fn write_private_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    use std::io::Write as _;
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(path)?;
        f.write_all(bytes)?;
        f.flush()
    }
    #[cfg(not(unix))]
    {
        let mut f = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)?;
        f.write_all(bytes)?;
        f.flush()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_temp_dir(label: &str) -> PathBuf {
        let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "ligma-config-test-{label}-{}-{seq}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn missing_config_returns_default() {
        let dir = unique_temp_dir("missing");
        let cfg = load_from(&dir.join("config.json")).unwrap();
        assert_eq!(cfg, AppConfig::default());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn save_and_load_round_trip() {
        let dir = unique_temp_dir("roundtrip");
        let path = dir.join("nested").join("config.json");
        let mut cfg = AppConfig {
            dark_mode: false,
            last_project_path: Some(PathBuf::from("/tmp/demo")),
            hf_cache_dir: Some(PathBuf::from("/tmp/hf")),
            ..AppConfig::default()
        };
        cfg.link_project("Demo".to_owned(), PathBuf::from("/tmp/demo"));

        save_to(&path, &cfg).unwrap();
        let loaded = load_from(&path).unwrap();
        assert_eq!(loaded, cfg);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn corrupt_config_returns_parse_error() {
        let dir = unique_temp_dir("corrupt");
        let path = dir.join("config.json");
        fs::write(&path, "{ not valid json").unwrap();
        assert!(matches!(load_from(&path), Err(ConfigError::Parse(_))));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn link_project_deduplicates_and_unlink_clears_last() {
        let mut cfg = AppConfig::default();
        let p1 = PathBuf::from("/projects/a");
        let p2 = PathBuf::from("/projects/b");

        cfg.link_project("A".to_owned(), p1.clone());
        cfg.link_project("B".to_owned(), p2.clone());
        cfg.link_project("A Renamed".to_owned(), p1.clone());
        cfg.last_project_path = Some(p1.clone());

        assert_eq!(cfg.linked_projects.len(), 2);
        assert_eq!(cfg.linked_projects[0].name, "A Renamed");
        assert_eq!(cfg.linked_projects[0].path, p1);

        cfg.unlink_project(&p1);
        assert_eq!(cfg.linked_projects.len(), 1);
        assert_eq!(cfg.linked_projects[0].path, p2);
        assert_eq!(cfg.last_project_path, None);
    }

    #[test]
    fn queue_behavior_defaults_to_batching_and_round_trips() {
        let legacy: AppConfig = serde_json::from_str(r#"{"dark_mode":false}"#).unwrap();
        assert_eq!(legacy.queue_behavior, QueueBehavior::Batching);

        let mut cfg = AppConfig::default();
        assert_eq!(cfg.queue_behavior, QueueBehavior::Batching);
        cfg.queue_behavior = QueueBehavior::Continuous;
        let json = serde_json::to_string(&cfg).unwrap();
        assert!(json.contains("\"queue_behavior\":\"continuous\""));
        let back: AppConfig = serde_json::from_str(&json).unwrap();
        assert_eq!(back.queue_behavior, QueueBehavior::Continuous);
    }

    #[test]
    fn default_config_path_is_isolated_to_temp_dir_under_tests() {
        let p = default_config_path();
        assert!(
            p.starts_with(std::env::temp_dir()),
            "test default_config_path must stay inside temp_dir, got: {}",
            p.display()
        );
    }

    #[test]
    fn constant_time_eq_and_lan_auth_token_behave_safely() {
        assert!(constant_time_eq(b"secret-token", b"secret-token"));
        assert!(!constant_time_eq(b"secret-token", b"secret-tokeN"));
        assert!(!constant_time_eq(b"short", b"much-longer"));
        assert!(constant_time_eq(b"", b""));

        let t1 = generate_lan_auth_token();
        let t2 = generate_lan_auth_token();
        assert_eq!(t1.len(), 64);
        assert!(t1.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(t1, t2);
    }
}
