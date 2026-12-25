//! Hugging Face OAuth 2.0 (PKCE) & access-token authentication, OS keychain storage
//! (`rune::credentials`), automatic refresh-token rotation, and `whoami-v2` verification
//! (always invoked off the UI thread).

use std::collections::hash_map::RandomState;
use std::fmt;
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rune::credentials::{CredentialError, Credentials};
use serde::{Deserialize, Serialize};

pub const HF_CREDENTIAL_SERVICE: &str = "ligma.huggingface";
pub const HF_CREDENTIAL_ACCOUNT: &str = "access_token";
pub const HF_OAUTH_META_SERVICE: &str = "ligma.huggingface.oauth";
pub const HF_OAUTH_META_ACCOUNT: &str = "oauth_meta";

/// Public Hugging Face OAuth 2.0 `client_id` (PKCE, no client secret).
/// Register once at <https://huggingface.co/settings/applications> as a **Public** OAuth app
/// with Redirect URI `http://127.0.0.1/callback` and scopes `openid`, `profile`, `read-repos`,
/// `gated-repos`. Can also be overridden at runtime with `LIGMA_HF_OAUTH_CLIENT_ID`.
pub const HF_OAUTH_CLIENT_ID: &str = "f6835f1b-a3f6-4fb5-9d36-a0bfb216eced";
pub const HF_OAUTH_AUTHORIZE_URL: &str = "https://huggingface.co/oauth/authorize";
pub const HF_OAUTH_TOKEN_URL: &str = "https://huggingface.co/oauth/token";
pub const HF_OAUTH_SCOPES: &str = "openid profile read-repos gated-repos";
const WHOAMI_URL: &str = "https://huggingface.co/api/whoami-v2";
const OAUTH_TIMEOUT: Duration = Duration::from_secs(300);
const OAUTH_REFRESH_SKEW_SECS: u64 = 300;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenSource {
    OAuth,
    Keychain,
    EnvVar,
    CachedFile,
}

impl TokenSource {
    pub fn label(self) -> &'static str {
        match self {
            TokenSource::OAuth => "Hugging Face OAuth",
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
    SigningIn,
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
    Cancelled,
    OAuthNotConfigured,
    OAuthDenied(String),
    Credential(CredentialError),
    Network(String),
    InvalidResponse(String),
}

impl fmt::Display for HfAuthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HfAuthError::EmptyToken => write!(f, "enter a Hugging Face access token"),
            HfAuthError::Unauthorized => {
                write!(f, "invalid, expired, or revoked Hugging Face token")
            }
            HfAuthError::Cancelled => write!(f, "Hugging Face sign-in cancelled"),
            HfAuthError::OAuthNotConfigured => write!(
                f,
                "Hugging Face OAuth client_id is not configured yet (set HF_OAUTH_CLIENT_ID or LIGMA_HF_OAUTH_CLIENT_ID, or paste an access token below)"
            ),
            HfAuthError::OAuthDenied(msg) => write!(f, "Hugging Face OAuth failed: {msg}"),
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

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OAuthMetadata {
    pub client_id: String,
    #[serde(default)]
    pub refresh_token: Option<String>,
    #[serde(default)]
    pub expires_at_epoch_secs: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OAuthSession {
    pub access_token: String,
    pub refresh_token: Option<String>,
    pub expires_at_epoch_secs: Option<u64>,
    pub client_id: String,
    pub username: String,
}

#[derive(Deserialize)]
struct OAuthTokenResponse {
    access_token: String,
    #[serde(default)]
    refresh_token: Option<String>,
    #[serde(default)]
    expires_in: Option<u64>,
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Resolves the configured Hugging Face Public OAuth `client_id` (env override first, then
/// compile-time `HF_OAUTH_CLIENT_ID`).
pub fn resolve_oauth_client_id() -> Option<String> {
    if let Ok(env_id) = std::env::var("LIGMA_HF_OAUTH_CLIENT_ID") {
        let trimmed = env_id.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    let trimmed = HF_OAUTH_CLIENT_ID.trim();
    if !trimmed.is_empty() {
        return Some(trimmed.to_owned());
    }
    None
}

/// Resolves the default Hugging Face home directory (`$HF_HOME` or `~/.cache/huggingface`).
pub fn default_hf_home() -> PathBuf {
    if let Some(hf_home) = std::env::var_os("HF_HOME")
        && !hf_home.is_empty()
    {
        return PathBuf::from(hf_home);
    }
    if let Some(home) = crate::config::user_home_dir() {
        return home.join(".cache").join("huggingface");
    }
    PathBuf::from(".cache").join("huggingface")
}

fn read_oauth_metadata(store: &Credentials) -> Option<OAuthMetadata> {
    let cred = store.read(HF_OAUTH_META_SERVICE).ok()??;
    let raw = std::str::from_utf8(cred.secret()).ok()?;
    serde_json::from_str::<OAuthMetadata>(raw).ok()
}

fn save_oauth_metadata(store: &Credentials, meta: &OAuthMetadata) -> Result<(), HfAuthError> {
    let json =
        serde_json::to_string(meta).map_err(|e| HfAuthError::InvalidResponse(e.to_string()))?;
    store.write(
        HF_OAUTH_META_SERVICE,
        HF_OAUTH_META_ACCOUNT,
        json.as_bytes(),
    )?;
    Ok(())
}

/// Resolves an existing HF token in priority order: OS keychain (with automatic OAuth refresh
/// when near/past expiration) -> `HF_TOKEN` -> `$HF_HOME/token`.
pub fn resolve_token(store: &Credentials) -> Option<(String, TokenSource)> {
    if let Ok(Some(cred)) = store.read(HF_CREDENTIAL_SERVICE)
        && let Ok(raw) = std::str::from_utf8(cred.secret())
    {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            if let Some(meta) = read_oauth_metadata(store) {
                let needs_refresh = meta.expires_at_epoch_secs.is_some_and(|exp| {
                    now_epoch_secs().saturating_add(OAUTH_REFRESH_SKEW_SECS) >= exp
                });
                if needs_refresh
                    && let Some(ref rt) = meta.refresh_token
                    && !rt.trim().is_empty()
                    && let Ok(refreshed) =
                        refresh_oauth_token(&meta.client_id, rt, HF_OAUTH_TOKEN_URL)
                {
                    let new_meta = OAuthMetadata {
                        client_id: meta.client_id.clone(),
                        refresh_token: refreshed
                            .refresh_token
                            .or_else(|| meta.refresh_token.clone()),
                        expires_at_epoch_secs: refreshed
                            .expires_in
                            .map(|secs| now_epoch_secs().saturating_add(secs)),
                    };
                    let _ = store.write(
                        HF_CREDENTIAL_SERVICE,
                        HF_CREDENTIAL_ACCOUNT,
                        refreshed.access_token.as_bytes(),
                    );
                    let _ = save_oauth_metadata(store, &new_meta);
                    return Some((refreshed.access_token, TokenSource::OAuth));
                }
                return Some((trimmed.to_owned(), TokenSource::OAuth));
            }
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
    let _ = store.delete(HF_OAUTH_META_SERVICE);
    Ok(())
}

pub fn save_oauth_session(store: &Credentials, session: &OAuthSession) -> Result<(), HfAuthError> {
    let trimmed = session.access_token.trim();
    if trimmed.is_empty() {
        return Err(HfAuthError::EmptyToken);
    }
    store.write(
        HF_CREDENTIAL_SERVICE,
        HF_CREDENTIAL_ACCOUNT,
        trimmed.as_bytes(),
    )?;
    save_oauth_metadata(
        store,
        &OAuthMetadata {
            client_id: session.client_id.clone(),
            refresh_token: session.refresh_token.clone(),
            expires_at_epoch_secs: session.expires_at_epoch_secs,
        },
    )?;
    Ok(())
}

pub fn clear_token(store: &Credentials) -> Result<(), HfAuthError> {
    let first_res = store.delete(HF_CREDENTIAL_SERVICE);
    let _ = store.delete(HF_OAUTH_META_SERVICE);
    first_res?;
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
        .header("User-Agent", concat!("ligma/", env!("CARGO_PKG_VERSION")))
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

/// Pure-Rust streaming RFC 6234 SHA-256 (used for PKCE `S256` and content-addressed provenance blobs).
pub struct Sha256Hasher {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256Hasher {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(h: &mut [u32; 8], chunk: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = *h;
        for (&k_i, &w_i) in Self::K.iter().zip(w.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(k_i)
                .wrapping_add(w_i);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.saturating_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                Self::compress(&mut self.state, &block);
                self.buf_len = 0;
            }
        }
        let (chunks, rem) = data.as_chunks::<64>();
        for chunk in chunks {
            Self::compress(&mut self.state, chunk);
        }
        if !rem.is_empty() {
            self.buf[..rem.len()].copy_from_slice(rem);
            self.buf_len = rem.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            Self::compress(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        Self::compress(&mut self.state, &block);

        let mut out = [0u8; 32];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }
}

/// Pure-Rust RFC 6234 SHA-256 (used for PKCE `S256` challenge derivation without external crates).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256Hasher::new();
    h.update(data);
    h.finalize()
}

/// Streams a file in 64 KiB chunks and returns `(lowercase_sha256_hex, size_bytes)`.
pub fn sha256_file_hex(path: &std::path::Path) -> std::io::Result<(String, u64)> {
    use std::io::Read;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    let mut size = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        size = size.saturating_add(n as u64);
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for b in digest {
        hex.push(HEX[(b >> 4) as usize] as char);
        hex.push(HEX[(b & 0x0f) as usize] as char);
    }
    Ok((hex, size))
}

/// Unpadded URL-safe Base64 encoding (RFC 4648 §5) for PKCE verifier/challenge and state.
pub fn base64url_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    let mut out = String::with_capacity((input.len() * 4).div_ceil(3));
    for chunk in input.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
        out.push(TABLE[(b0 >> 2) as usize] as char);
        out.push(TABLE[(((b0 & 0x03) << 4) | (b1 >> 4)) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[(((b1 & 0x0f) << 2) | (b2 >> 6)) as usize] as char);
        }
        if chunk.len() > 2 {
            out.push(TABLE[(b2 & 0x3f) as usize] as char);
        }
    }
    out
}

/// Computes the RFC 7636 `S256` PKCE `code_challenge` from `code_verifier`.
pub fn pkce_s256_challenge(verifier: &str) -> String {
    base64url_encode(&sha256(verifier.as_bytes()))
}

fn fill_random_bytes(buf: &mut [u8]) {
    #[cfg(unix)]
    if let Ok(mut f) = fs::File::open("/dev/urandom")
        && f.read_exact(buf).is_ok()
    {
        return;
    }
    // Cross-platform OS-seeded fallback (`RandomState::new()` draws from OS entropy on
    // Windows `BCryptGenRandom`, macOS `arc4random`, and Linux `getrandom`).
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

/// Generates a random PKCE `(code_verifier, code_challenge)` pair plus a CSRF `state` token.
pub fn generate_pkce_and_state() -> (String, String, String) {
    let mut verifier_bytes = [0u8; 32];
    let mut state_bytes = [0u8; 24];
    fill_random_bytes(&mut verifier_bytes);
    fill_random_bytes(&mut state_bytes);
    let verifier = base64url_encode(&verifier_bytes);
    let challenge = pkce_s256_challenge(&verifier);
    let state = base64url_encode(&state_bytes);
    (verifier, challenge, state)
}

pub(crate) fn url_encode_component(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

pub(crate) fn url_decode_component(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
        } else if bytes[i] == b'%' && i + 2 < bytes.len() {
            let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
            if let Ok(val) = u8::from_str_radix(hex, 16) {
                out.push(val);
                i += 3;
                continue;
            }
            out.push(bytes[i]);
            i += 1;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Builds the Hugging Face OAuth 2.0 PKCE authorization URL.
pub fn build_oauth_authorize_url(
    client_id: &str,
    redirect_uri: &str,
    state: &str,
    code_challenge: &str,
) -> String {
    format!(
        "{HF_OAUTH_AUTHORIZE_URL}?client_id={}&redirect_uri={}&response_type=code&scope={}&state={}&code_challenge={}&code_challenge_method=S256",
        url_encode_component(client_id),
        url_encode_component(redirect_uri),
        url_encode_component(HF_OAUTH_SCOPES),
        url_encode_component(state),
        url_encode_component(code_challenge),
    )
}

fn parse_callback_query(target: &str) -> Option<Vec<(String, String)>> {
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p, q),
        None => (target, ""),
    };
    if path != "/callback" {
        return None;
    }
    let mut params = Vec::new();
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        params.push((url_decode_component(k), url_decode_component(v)));
    }
    Some(params)
}

fn write_http_html(mut stream: impl Write, status: &str, title: &str, body: &str) {
    let html = format!(
        "<!doctype html><html><head><meta charset=\"utf-8\"><title>{title}</title>\
        <style>body{{font-family:system-ui,-apple-system,sans-serif;background:#111318;color:#eef1f6;\
        display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;}}\
        .card{{max-width:460px;padding:28px 32px;border-radius:12px;background:#1a1e26;\
        border:1px solid #2d3442;text-align:center;}}h1{{margin:0 0 10px;font-size:19px;}}\
        p{{margin:0;color:#aeb7c6;font-size:14px;line-height:1.5;}}</style></head>\
        <body><div class=\"card\"><h1>{title}</h1><p>{body}</p></div></body></html>"
    );
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{html}",
        html.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn exchange_code_for_token(
    token_url: &str,
    client_id: &str,
    code: &str,
    redirect_uri: &str,
    code_verifier: &str,
) -> Result<OAuthTokenResponse, HfAuthError> {
    let form = format!(
        "grant_type=authorization_code&client_id={}&code={}&redirect_uri={}&code_verifier={}",
        url_encode_component(client_id),
        url_encode_component(code),
        url_encode_component(redirect_uri),
        url_encode_component(code_verifier),
    );
    post_oauth_token_form(token_url, &form)
}

fn refresh_oauth_token(
    client_id: &str,
    refresh_token: &str,
    token_url: &str,
) -> Result<OAuthTokenResponse, HfAuthError> {
    let form = format!(
        "grant_type=refresh_token&client_id={}&refresh_token={}",
        url_encode_component(client_id),
        url_encode_component(refresh_token),
    );
    post_oauth_token_form(token_url, &form)
}

fn post_oauth_token_form(
    token_url: &str,
    form_body: &str,
) -> Result<OAuthTokenResponse, HfAuthError> {
    let agent = ureq::Agent::config_builder()
        .timeout_global(Some(Duration::from_secs(20)))
        .http_status_as_error(false)
        .build()
        .new_agent();

    let mut response = agent
        .post(token_url)
        .header("Content-Type", "application/x-www-form-urlencoded")
        .header("Accept", "application/json")
        .header("User-Agent", concat!("ligma/", env!("CARGO_PKG_VERSION")))
        .send(form_body)
        .map_err(|e| HfAuthError::Network(e.to_string()))?;

    let status = response.status().as_u16();
    let body = response
        .body_mut()
        .read_to_string()
        .map_err(|e| HfAuthError::InvalidResponse(e.to_string()))?;

    if !(200..300).contains(&status) {
        let detail = serde_json::from_str::<serde_json::Value>(&body)
            .ok()
            .and_then(|v| {
                v.get("error_description")
                    .or_else(|| v.get("error"))
                    .and_then(|s| s.as_str())
                    .map(str::to_owned)
            })
            .unwrap_or_else(|| format!("HTTP {status}"));
        return Err(HfAuthError::OAuthDenied(detail));
    }

    let parsed: OAuthTokenResponse =
        serde_json::from_str(&body).map_err(|e| HfAuthError::InvalidResponse(e.to_string()))?;
    if parsed.access_token.trim().is_empty() {
        return Err(HfAuthError::InvalidResponse(
            "empty `access_token` in OAuth response".to_owned(),
        ));
    }
    Ok(parsed)
}

/// Runs the full desktop OAuth 2.0 Authorization Code + PKCE flow against Hugging Face using
/// an ephemeral loopback HTTP callback (`http://127.0.0.1:<port>/callback`).
/// Blocks; always invoke off the UI thread.
pub fn run_oauth_pkce_flow(
    client_id: &str,
    cancel: &AtomicBool,
    open_browser: impl FnOnce(&str) -> Result<(), String>,
) -> Result<OAuthSession, HfAuthError> {
    let trimmed_client = client_id.trim();
    if trimmed_client.is_empty() {
        return Err(HfAuthError::OAuthNotConfigured);
    }

    let listener = TcpListener::bind("127.0.0.1:0")
        .map_err(|e| HfAuthError::Network(format!("could not bind loopback callback: {e}")))?;
    let port = listener
        .local_addr()
        .map_err(|e| HfAuthError::Network(e.to_string()))?
        .port();
    listener
        .set_nonblocking(true)
        .map_err(|e| HfAuthError::Network(e.to_string()))?;

    let redirect_uri = format!("http://127.0.0.1:{port}/callback");
    let (verifier, challenge, expected_state) = generate_pkce_and_state();
    let authorize_url =
        build_oauth_authorize_url(trimmed_client, &redirect_uri, &expected_state, &challenge);

    open_browser(&authorize_url).map_err(HfAuthError::Network)?;

    let deadline = Instant::now() + OAUTH_TIMEOUT;
    let auth_code = loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(HfAuthError::Cancelled);
        }
        if Instant::now() >= deadline {
            return Err(HfAuthError::OAuthDenied(
                "timed out waiting for browser callback".to_owned(),
            ));
        }

        match listener.accept() {
            Ok((mut stream, _addr)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                let mut req_buf = [0u8; 8192];
                let mut total = 0usize;
                while total < req_buf.len() {
                    match stream.read(&mut req_buf[total..]) {
                        Ok(0) => break,
                        Ok(n) => {
                            total += n;
                            if req_buf[..total].windows(2).any(|w| w == b"\r\n") {
                                break;
                            }
                        }
                        Err(_) => break,
                    }
                }
                let req_str = String::from_utf8_lossy(&req_buf[..total]);
                let target = req_str
                    .lines()
                    .next()
                    .and_then(|line| line.split_whitespace().nth(1))
                    .unwrap_or("/");

                let Some(params) = parse_callback_query(target) else {
                    write_http_html(
                        &mut stream,
                        "404 Not Found",
                        "Not Found",
                        "Waiting for Hugging Face OAuth callback.",
                    );
                    continue;
                };

                let get_param = |name: &str| {
                    params
                        .iter()
                        .find(|(k, _)| k == name)
                        .map(|(_, v)| v.clone())
                };

                if let Some(err) = get_param("error") {
                    let desc = get_param("error_description").unwrap_or(err);
                    write_http_html(
                        &mut stream,
                        "400 Bad Request",
                        "Hugging Face Sign-In Cancelled",
                        "Authorization was not completed. You can close this tab and return to ligma.",
                    );
                    return Err(HfAuthError::OAuthDenied(desc));
                }

                let state = get_param("state").unwrap_or_default();
                if !crate::config::constant_time_eq(state.as_bytes(), expected_state.as_bytes()) {
                    write_http_html(
                        &mut stream,
                        "400 Bad Request",
                        "Invalid OAuth State",
                        "Ignoring an unexpected or stale sign-in callback. Complete authorization in the active browser tab.",
                    );
                    continue;
                }

                let Some(code) = get_param("code").filter(|c| !c.trim().is_empty()) else {
                    write_http_html(
                        &mut stream,
                        "400 Bad Request",
                        "Missing Authorization Code",
                        "No authorization code was returned. Please try again from ligma.",
                    );
                    return Err(HfAuthError::OAuthDenied(
                        "missing authorization code".to_owned(),
                    ));
                };

                write_http_html(
                    &mut stream,
                    "200 OK",
                    "Signed in to Hugging Face",
                    "Authentication succeeded. You can close this tab and return to ligma.",
                );
                break code;
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => {
                return Err(HfAuthError::Network(format!("callback accept error: {e}")));
            }
        }
    };

    let token_resp = exchange_code_for_token(
        HF_OAUTH_TOKEN_URL,
        trimmed_client,
        &auth_code,
        &redirect_uri,
        &verifier,
    )?;
    let username = verify_token(&token_resp.access_token)?;
    let expires_at_epoch_secs = token_resp
        .expires_in
        .map(|secs| now_epoch_secs().saturating_add(secs));

    Ok(OAuthSession {
        access_token: token_resp.access_token,
        refresh_token: token_resp.refresh_token,
        expires_at_epoch_secs,
        client_id: trimmed_client.to_owned(),
        username,
    })
}

/// Opens `url` in the user's default browser (macOS, Linux, Windows).
pub fn open_url_in_system_browser(url: &str) -> Result<(), String> {
    if !url.starts_with("http://") && !url.starts_with("https://") {
        return Err("refusing to open non-HTTP(S) URL".to_owned());
    }
    #[cfg(target_os = "macos")]
    let status = std::process::Command::new("open").arg(url).status();
    #[cfg(target_os = "linux")]
    let status = std::process::Command::new("xdg-open").arg(url).status();
    #[cfg(target_os = "windows")]
    let status = std::process::Command::new("rundll32.exe")
        .args(["url.dll,FileProtocolHandler", url])
        .status();
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    let status: std::io::Result<std::process::ExitStatus> = Err(std::io::Error::new(
        std::io::ErrorKind::Unsupported,
        "unsupported OS",
    ));

    match status {
        Ok(s) if s.success() => Ok(()),
        Ok(s) => Err(format!("browser launcher exited with {s}")),
        Err(e) => Err(format!("could not open browser: {e}")),
    }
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

    #[test]
    fn oauth_session_persists_and_clears_metadata() {
        let store = Credentials::memory();
        let session = OAuthSession {
            access_token: "hf_oauth_access_123".to_owned(),
            refresh_token: Some("hf_oauth_refresh_456".to_owned()),
            expires_at_epoch_secs: Some(now_epoch_secs() + 3600),
            client_id: "test-client-id".to_owned(),
            username: "studio-user".to_owned(),
        };
        save_oauth_session(&store, &session).unwrap();

        let (tok, source) = resolve_token(&store).unwrap();
        assert_eq!(tok, "hf_oauth_access_123");
        assert_eq!(source, TokenSource::OAuth);

        // Overwriting with manual token clears stale OAuth metadata.
        save_token(&store, "hf_manual_tok").unwrap();
        let (tok2, source2) = resolve_token(&store).unwrap();
        assert_eq!(tok2, "hf_manual_tok");
        assert_eq!(source2, TokenSource::Keychain);

        clear_token(&store).unwrap();
        assert!(store.read(HF_CREDENTIAL_SERVICE).unwrap().is_none());
        assert!(store.read(HF_OAUTH_META_SERVICE).unwrap().is_none());
    }

    #[test]
    fn pkce_s256_matches_rfc7636_appendix_b_vector() {
        // RFC 7636 Appendix B official test vector:
        let verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk";
        let expected_challenge = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM";
        assert_eq!(pkce_s256_challenge(verifier), expected_challenge);
    }

    #[test]
    fn oauth_authorize_url_and_callback_parser_work() {
        let url = build_oauth_authorize_url(
            "pub-client-123",
            "http://127.0.0.1:41234/callback",
            "state_abc",
            "chal_xyz",
        );
        assert!(url.starts_with("https://huggingface.co/oauth/authorize?"));
        assert!(url.contains("client_id=pub-client-123"));
        assert!(url.contains("redirect_uri=http%3A%2F%2F127.0.0.1%3A41234%2Fcallback"));
        assert!(url.contains("code_challenge=chal_xyz"));
        assert!(url.contains("code_challenge_method=S256"));
        assert!(url.contains("read-repos"));
        assert!(url.contains("gated-repos"));

        assert!(parse_callback_query("/favicon.ico").is_none());
        let params =
            parse_callback_query("/callback?code=abc%20123&state=st_1").expect("callback params");
        assert_eq!(
            params,
            vec![
                ("code".to_owned(), "abc 123".to_owned()),
                ("state".to_owned(), "st_1".to_owned()),
            ]
        );
    }
}
