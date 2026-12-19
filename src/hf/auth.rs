//! Hugging Face token resolution, OS keychain storage (`rune::credentials`),
//! and `whoami-v2` verification (always invoked off the UI thread).

use std::fmt;
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use rune::credentials::{CredentialError, Credentials};

pub const HF_CREDENTIAL_SERVICE: &str = "ligma.huggingface";
pub const HF_CREDENTIAL_ACCOUNT: &str = "access_token";
const WHOAMI_URL: &str = "https://huggingface.co/api/whoami-v2";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenSource {
    Keychain,
    EnvVar,
    CachedFile,
}

impl TokenSource {
    pub fn label(self) -> &'static str {
        match self {
            TokenSource::Keychain => "Keychain",
            TokenSource::EnvVar => "HF_TOKEN",
            TokenSource::CachedFile => "HF cache token",
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum HfAuthState {
    #[default]
    SignedOut,
    Verifying,
    SignedIn {
        username: String,
        source: TokenSource,
    },
    Error(String),
}

#[derive(Debug)]
pub enum HfAuthError {
    EmptyToken,
    Unauthorized,
    Credential(CredentialError),
    Network(String),
    InvalidResponse(String),
}

impl fmt::Display for HfAuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HfAuthError::EmptyToken => write!(f, "enter a Hugging Face access token"),
            HfAuthError::Unauthorized => write!(f, "invalid or revoked Hugging Face token"),
            HfAuthError::Credential(e) => write!(f, "keychain error: {e}"),
            HfAuthError::Network(msg) => write!(f, "network error: {msg}"),
            HfAuthError::InvalidResponse(msg) => write!(f, "unexpected HF response: {msg}"),
        }
    }
}

impl std::error::Error for HfAuthError {}

impl From<CredentialError> for HfAuthError {
    fn from(err: CredentialError) -> Self {
        HfAuthError::Credential(err)
    }
}

/// Resolves the default Hugging Face home directory (`$HF_HOME` or `~/.cache/huggingface`).
pub fn default_hf_home() -> PathBuf {
    if let Some(hf_home) = std::env::var_os("HF_HOME")
        && !hf_home.is_empty()
    {
        return PathBuf::from(hf_home);
    }
    if let Some(home) = std::env::var_os("HOME") {
        return PathBuf::from(home).join(".cache").join("huggingface");
    }
    PathBuf::from(".cache").join("huggingface")
}

/// Resolves an existing HF token in priority order: OS keychain -> `HF_TOKEN` -> `$HF_HOME/token`.
pub fn resolve_token(store: &Credentials) -> Option<(String, TokenSource)> {
    if let Ok(Some(cred)) = store.read(HF_CREDENTIAL_SERVICE)
        && let Ok(raw) = std::str::from_utf8(cred.secret())
    {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            return Some((trimmed.to_owned(), TokenSource::Keychain));
        }
    }

    if let Ok(env_tok) = std::env::var("HF_TOKEN") {
        let trimmed = env_tok.trim();
        if !trimmed.is_empty() {
            return Some((trimmed.to_owned(), TokenSource::EnvVar));
        }
    }

    let token_file = default_hf_home().join("token");
    if let Ok(file_tok) = fs::read_to_string(token_file) {
        let trimmed = file_tok.trim();
        if !trimmed.is_empty() {
            return Some((trimmed.to_owned(), TokenSource::CachedFile));
        }
    }

    None
}

pub fn save_token(store: &Credentials, token: &str) -> Result<(), HfAuthError> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Err(HfAuthError::EmptyToken);
    }
    store.write(
        HF_CREDENTIAL_SERVICE,
        HF_CREDENTIAL_ACCOUNT,
        trimmed.as_bytes(),
    )?;
    Ok(())
}

pub fn clear_token(store: &Credentials) -> Result<(), HfAuthError> {
    let _ = store.delete(HF_CREDENTIAL_SERVICE)?;
    Ok(())
}

/// Pure JSON parser for `GET /api/whoami-v2` responses.
pub fn parse_whoami_username(body: &str) -> Result<String, HfAuthError> {
    let value: serde_json::Value =
        serde_json::from_str(body).map_err(|e| HfAuthError::InvalidResponse(e.to_string()))?;
    let name = value
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| HfAuthError::InvalidResponse("missing `name` field".to_owned()))?;
    Ok(name.to_owned())
}

/// Verifies `token` against Hugging Face Hub (`whoami-v2`). Blocks; call off the UI thread.
pub fn verify_token(token: &str) -> Result<String, HfAuthError> {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return Err(HfAuthError::EmptyToken);
    }

    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(15)))
        .http_status_as_error(false)
        .build()
        .new_agent();

    let mut response = agent
        .get(WHOAMI_URL)
        .header("Authorization", &format!("Bearer {trimmed}"))
        .header("User-Agent", "ligma/0.1")
        .call()
        .map_err(|e| HfAuthError::Network(e.to_string()))?;

    let status = response.status().as_u16();
    if status == 401 || status == 403 {
        return Err(HfAuthError::Unauthorized);
    }
    if !(200..300).contains(&status) {
        return Err(HfAuthError::Network(format!("HTTP {status}")));
    }

    let body = response
        .body_mut()
        .read_to_string()
        .map_err(|e| HfAuthError::InvalidResponse(e.to_string()))?;
    parse_whoami_username(&body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_whoami_valid_and_invalid_payloads() {
        assert_eq!(
            parse_whoami_username(r#"{"name":"studio-user","type":"user"}"#).unwrap(),
            "studio-user"
        );
        assert!(matches!(
            parse_whoami_username(r#"{"name":"   "}"#),
            Err(HfAuthError::InvalidResponse(_))
        ));
        assert!(matches!(
            parse_whoami_username(r#"{"type":"user"}"#),
            Err(HfAuthError::InvalidResponse(_))
        ));
        assert!(matches!(
            parse_whoami_username("not json"),
            Err(HfAuthError::InvalidResponse(_))
        ));
    }

    #[test]
    fn keychain_memory_store_write_read_delete() {
        let store = Credentials::memory();
        assert!(save_token(&store, "  ").is_err());

        save_token(&store, "hf_test_token_123").unwrap();
        let (tok, source) = resolve_token(&store).unwrap();
        assert_eq!(tok, "hf_test_token_123");
        assert_eq!(source, TokenSource::Keychain);

        clear_token(&store).unwrap();
        assert!(store.read(HF_CREDENTIAL_SERVICE).unwrap().is_none());
    }
}
