//! Pure-Rust HTTP/1.1 LAN API server (`0.0.0.0:<port>`) + UDP LAN discovery responder.

use serde::Serialize;
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::bundle;
use crate::coordinator::JobCoordinator;
use crate::network::protocol::{
    DISCOVERY_MAGIC, DiscoveryBeacon, JOB_SEQ, LocalNodeSnapshot, RemoteExpandPromptRequest,
    RemoteExpandPromptResponse, RemoteStoryCharacterRequest, RemoteStoryCharacterResponse,
    RemoteVisionDescribeRequest, RemoteVisionDescribeResponse, ServerInfo,
};

const MAX_HTTP_HEADER_BYTES: usize = 64 * 1024;
const MAX_JOB_BUNDLE_BYTES: u64 = 2 * 1024 * 1024 * 1024; // 2 GiB safety limit
const MAX_CONCURRENT_HTTP_CONNS: usize = 8;

/// RAII slot guarding bounded concurrent LAN HTTP connections.
struct HttpConnGuard(Arc<AtomicUsize>);

impl Drop for HttpConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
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
        static STAGING_SWEEP_ONCE: std::sync::Once = std::sync::Once::new();
        STAGING_SWEEP_ONCE.call_once(|| {
            let staging_root = lan_server_staging_root();
            sweep_stale_staging_dirs(&staging_root);
        });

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
    let active_conns = Arc::new(AtomicUsize::new(0));
    while !stop.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((mut stream, peer)) => {
                let prev = active_conns.fetch_add(1, Ordering::Relaxed);
                if prev >= MAX_CONCURRENT_HTTP_CONNS {
                    active_conns.fetch_sub(1, Ordering::Relaxed);
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                    let _ = write_http_response(
                        &mut stream,
                        "503 Service Unavailable",
                        "text/plain",
                        b"Server busy (too many concurrent connections)",
                    );
                    continue;
                }
                let slot = HttpConnGuard(Arc::clone(&active_conns));
                let node_c = Arc::clone(&node);
                let coord_c = Arc::clone(&coordinator);
                if std::thread::Builder::new()
                    .name("ligma-lan-conn".to_owned())
                    .spawn(move || {
                        let _slot = slot;
                        handle_http_connection(stream, peer, node_c, coord_c);
                    })
                    .is_err()
                {
                    // `slot` drops immediately here, decrementing `active_conns`.
                }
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
    range_start: Option<u64>,
    bearer_token: Option<String>,
}

pub(super) fn parse_range_start(val: &str) -> Option<u64> {
    let rest = val.trim().strip_prefix("bytes=")?;
    let first = rest.split(',').next()?.trim();
    let (start_s, end_s) = first.split_once('-')?;
    if !end_s.trim().is_empty() {
        return None;
    }
    start_s.trim().parse::<u64>().ok()
}

pub(super) fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut String,
    max_bytes: usize,
) -> io::Result<usize> {
    buf.clear();
    let mut raw = Vec::new();
    let mut total = 0usize;
    loop {
        let available = reader.fill_buf()?;
        if available.is_empty() {
            break;
        }
        let consume = if let Some(pos) = available.iter().position(|&b| b == b'\n') {
            pos + 1
        } else {
            available.len()
        };
        if total.saturating_add(consume) > max_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HTTP line exceeded maximum length",
            ));
        }
        raw.extend_from_slice(&available[..consume]);
        let found_nl = available[consume - 1] == b'\n';
        reader.consume(consume);
        total += consume;
        if found_nl {
            break;
        }
    }
    let s = String::from_utf8(raw)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "invalid UTF-8 in HTTP line"))?;
    *buf = s;
    Ok(total)
}

fn read_http_body_limited<R: BufRead>(
    reader: &mut R,
    head: &ParsedHttpHead,
    max_bytes: u64,
) -> Result<Vec<u8>, String> {
    let mut body_bytes = Vec::new();
    if head.chunked {
        let mut chunked = ChunkedBodyReader::new(reader, max_bytes);
        chunked
            .read_to_end(&mut body_bytes)
            .map_err(|e| format!("invalid chunked request body: {e}"))?;
        if body_bytes.is_empty() {
            return Err("empty chunked request body".to_owned());
        }
        Ok(body_bytes)
    } else if let Some(len) = head.content_length
        && len > 0
        && len <= max_bytes
    {
        reader
            .take(len)
            .read_to_end(&mut body_bytes)
            .map_err(|e| format!("failed reading request body: {e}"))?;
        if body_bytes.len() as u64 != len {
            return Err("truncated request body".to_owned());
        }
        Ok(body_bytes)
    } else {
        Err("invalid or oversized request body".to_owned())
    }
}

pub(super) fn sanitize_untrusted_llm_model_fields(
    model_id: &str,
    gguf_file: Option<&str>,
    mmproj_file: Option<&str>,
) -> Result<(), String> {
    let mid = model_id.trim();
    if !mid.is_empty() {
        bundle::validate_untrusted_model_id(mid).map_err(|e| format!("unsafe model_id: {e}"))?;
    }
    if let Some(gf) = gguf_file.map(str::trim).filter(|s| !s.is_empty()) {
        bundle::validate_bundle_rel_path(gf).map_err(|e| format!("unsafe gguf_file: {e}"))?;
    }
    if let Some(mf) = mmproj_file.map(str::trim).filter(|s| !s.is_empty()) {
        bundle::validate_bundle_rel_path(mf).map_err(|e| format!("unsafe mmproj_file: {e}"))?;
    }
    Ok(())
}

fn read_http_head<R: BufRead>(reader: &mut R) -> Result<ParsedHttpHead, String> {
    let mut request_line = String::new();
    let n = read_bounded_line(reader, &mut request_line, MAX_HTTP_HEADER_BYTES)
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
    let mut content_length: Option<u64> = None;
    let mut chunked = false;
    let mut range_start = None;
    let mut bearer_token = None;
    loop {
        let remaining = MAX_HTTP_HEADER_BYTES.saturating_sub(total_bytes);
        if remaining == 0 {
            return Err("HTTP headers too large".to_owned());
        }
        let mut line = String::new();
        let read = read_bounded_line(reader, &mut line, remaining)
            .map_err(|e| format!("failed reading header: {e}"))?;
        if read == 0 {
            break;
        }
        total_bytes += read;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            let key = name.trim();
            if key.eq_ignore_ascii_case("content-length") {
                let len = val
                    .trim()
                    .parse::<u64>()
                    .map_err(|_| "invalid Content-Length header".to_owned())?;
                if let Some(prev) = content_length
                    && prev != len
                {
                    return Err("conflicting Content-Length headers".to_owned());
                }
                content_length = Some(len);
            } else if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            } else if key.eq_ignore_ascii_case("range") {
                range_start = parse_range_start(val);
            } else if key.eq_ignore_ascii_case("authorization") {
                let v = val.trim();
                if v.len() > 7 && v.as_bytes()[..7].eq_ignore_ascii_case(b"bearer ") {
                    let tok = v[7..].trim();
                    if !tok.is_empty() {
                        bearer_token = Some(tok.to_owned());
                    }
                }
            }
        }
    }

    Ok(ParsedHttpHead {
        method,
        target,
        content_length,
        chunked,
        range_start,
        bearer_token,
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
        let n = read_bounded_line(&mut self.inner, &mut line, MAX_HTTP_HEADER_BYTES)?;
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
                // Drain trailing CRLF/trailers with a bounded read.
                let mut trailer = String::new();
                let _ = read_bounded_line(&mut self.inner, &mut trailer, MAX_HTTP_HEADER_BYTES);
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

pub(crate) fn percent_encode_query(input: &str) -> String {
    input
        .split('/')
        .map(crate::hf::auth::url_encode_component)
        .collect::<Vec<_>>()
        .join("/")
}

fn query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=')
            && k == key
        {
            return Some(crate::hf::auth::url_decode_component(v));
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
    // Listener is non-blocking; on macOS/BSD accepted sockets inherit O_NONBLOCK.
    // Explicitly switch the accepted stream to blocking mode before reading/writing.
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_nodelay(true);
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

    // Enforce constant-time bearer token authentication on all `/api/v1/*` routes when configured.
    // Fail closed if the node RwLock is poisoned so auth can never silently disable itself.
    let expected_token = match node.read() {
        Ok(g) => g
            .auth_token
            .clone()
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty()),
        Err(_) => {
            let _ = write_http_response(
                &mut writer_stream,
                "500 Internal Server Error",
                "text/plain",
                b"LAN server internal state error.",
            );
            return;
        }
    };
    if let Some(expected) = expected_token {
        let authorized = head.bearer_token.as_deref().is_some_and(|provided| {
            crate::config::constant_time_eq(provided.as_bytes(), expected.as_bytes())
        });
        if !authorized {
            let _ = write_http_response(
                &mut writer_stream,
                "401 Unauthorized",
                "text/plain",
                b"Missing or invalid LAN server Authorization bearer token. Copy the server token from Settings -> Client / Server Networking.",
            );
            return;
        }
    }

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
            let _ = writer_stream.set_write_timeout(Some(Duration::from_secs(300)));
            let max_bytes: u64 = 32 * 1024 * 1024;
            let body_bytes = match read_http_body_limited(&mut reader, &head, max_bytes) {
                Ok(b) => b,
                Err(_) => {
                    let _ = write_http_response(
                        &mut writer_stream,
                        "400 Bad Request",
                        "text/plain",
                        b"invalid or oversized vision-describe request body",
                    );
                    return;
                }
            };
            let Ok(mut req) = serde_json::from_slice::<RemoteVisionDescribeRequest>(&body_bytes)
            else {
                let _ = write_http_response(
                    &mut writer_stream,
                    "400 Bad Request",
                    "text/plain",
                    b"invalid JSON for vision-describe",
                );
                return;
            };
            // Prevent LAN RCE, timeout DoS, & arbitrary file probing: never honor client-supplied
            // executable paths, extra CLI flags, unbounded timeouts, traversal paths, or flag-like model IDs.
            req.vision_llm.server_bin = "llama-server".to_owned();
            req.vision_llm.extra_args.clear();
            req.vision_llm.startup_timeout_secs =
                req.vision_llm.startup_timeout_secs.clamp(10, 300);
            req.vision_llm.request_timeout_secs =
                req.vision_llm.request_timeout_secs.clamp(15, 600);
            if let Err(msg) = sanitize_untrusted_llm_model_fields(
                &req.vision_llm.model_id,
                req.vision_llm.gguf_file.as_deref(),
                req.vision_llm.mmproj_file.as_deref(),
            ) {
                let _ = write_http_response(
                    &mut writer_stream,
                    "400 Bad Request",
                    "text/plain",
                    msg.as_bytes(),
                );
                return;
            }
            let Ok(img_bytes) = crate::prompt_expand::decode_base64(&req.image_b64) else {
                let _ = write_http_response(
                    &mut writer_stream,
                    "400 Bad Request",
                    "text/plain",
                    b"invalid base64 image payload",
                );
                return;
            };
            let item_label = if req.work_item_name.trim().is_empty() {
                format!("Reference #{} ({})", req.ref_idx + 1, req.role_label)
            } else {
                format!("{} (ref #{})", req.work_item_name.trim(), req.ref_idx + 1)
            };
            let model_short = req
                .vision_llm
                .model_id
                .rsplit('/')
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or("Vision LLM")
                .to_owned();
            let llm_guard = match coordinator.begin_remote_llm_task(
                req.client_name.clone(),
                peer.ip().to_string(),
                req.project_name.clone(),
                item_label,
                "VLM",
                model_short,
                format!("Describing reference #{}...", req.ref_idx + 1),
            ) {
                Ok(g) => g,
                Err(msg) => {
                    let _ = write_http_response(
                        &mut writer_stream,
                        "409 Conflict",
                        "text/plain",
                        msg.as_bytes(),
                    );
                    return;
                }
            };
            let ext = match req.image_ext.to_ascii_lowercase().as_str() {
                "jpg" | "jpeg" => "jpg",
                "webp" => "webp",
                "gif" => "gif",
                _ => "png",
            };
            let tmp_img = lan_server_staging_root().join(format!(
                "ref-{}-{}.{ext}",
                std::process::id(),
                crate::project::new_uuid_v4()
            ));
            if let Err(e) = write_private_temp_file(&tmp_img, &img_bytes) {
                let msg = format!("Server failed to stage reference image: {e}");
                llm_guard.finish_err(msg.clone());
                let resp = RemoteVisionDescribeResponse {
                    ok: false,
                    description: None,
                    summary: Some(msg),
                    details: None,
                };
                write_json_response(&mut writer_stream, "500 Internal Server Error", &resp);
                return;
            }
            let snap = node.read().map(|g| g.clone()).unwrap_or_default();
            let hub_dir = crate::hf::cache::resolve_hf_hub_dir(snap.hf_home.as_deref());
            let cancel = llm_guard.cancel_flag();
            let write_secs = req
                .vision_llm
                .request_timeout_secs
                .saturating_add(60)
                .max(300);
            let _ = writer_stream.set_write_timeout(Some(Duration::from_secs(write_secs)));
            let res = crate::prompt_expand::describe_single_reference_image(
                &req.vision_llm,
                &hub_dir,
                snap.hf_token.as_deref(),
                &tmp_img,
                req.adapter,
                &req.model_id,
                req.ref_idx,
                &req.role_label,
                &cancel,
            );
            let _ = fs::remove_file(&tmp_img);
            match res {
                Ok(desc) => {
                    llm_guard.finish_ok(format!("Described reference #{}", req.ref_idx + 1));
                    let resp = RemoteVisionDescribeResponse {
                        ok: true,
                        description: Some(desc),
                        summary: None,
                        details: None,
                    };
                    write_json_response(&mut writer_stream, "200 OK", &resp);
                }
                Err(fail) => {
                    llm_guard.finish_err(fail.summary.clone());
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
            let _ = writer_stream.set_write_timeout(Some(Duration::from_secs(300)));
            let max_bytes: u64 = 4 * 1024 * 1024;
            let body_bytes = match read_http_body_limited(&mut reader, &head, max_bytes) {
                Ok(b) => b,
                Err(_) => {
                    let _ = write_http_response(
                        &mut writer_stream,
                        "400 Bad Request",
                        "text/plain",
                        b"invalid or oversized expand-prompt request body",
                    );
                    return;
                }
            };
            let Ok(mut req) = serde_json::from_slice::<RemoteExpandPromptRequest>(&body_bytes)
            else {
                let _ = write_http_response(
                    &mut writer_stream,
                    "400 Bad Request",
                    "text/plain",
                    b"invalid JSON for expand-prompt",
                );
                return;
            };
            // Prevent LAN RCE, timeout DoS, & arbitrary file probing: never honor client-supplied
            // executable paths, extra CLI flags, unbounded timeouts, traversal paths, or flag-like model IDs.
            req.local_llm.server_bin = "llama-server".to_owned();
            req.local_llm.extra_args.clear();
            req.local_llm.startup_timeout_secs = req.local_llm.startup_timeout_secs.clamp(10, 300);
            req.local_llm.request_timeout_secs = req.local_llm.request_timeout_secs.clamp(15, 600);
            let write_secs = req
                .local_llm
                .request_timeout_secs
                .saturating_add(60)
                .max(300);
            let _ = writer_stream.set_write_timeout(Some(Duration::from_secs(write_secs)));
            if let Err(msg) = sanitize_untrusted_llm_model_fields(
                &req.local_llm.model_id,
                req.local_llm.gguf_file.as_deref(),
                None,
            ) {
                let _ = write_http_response(
                    &mut writer_stream,
                    "400 Bad Request",
                    "text/plain",
                    msg.as_bytes(),
                );
                return;
            }
            let item_label = if req.item.name.trim().is_empty() {
                "Work Item".to_owned()
            } else {
                req.item.name.clone()
            };
            let model_short = req
                .local_llm
                .model_id
                .rsplit('/')
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or("Local LLM")
                .to_owned();
            let status_msg = if req.is_audio {
                "Expanding audio prompt...".to_owned()
            } else {
                "Expanding prompt...".to_owned()
            };
            let llm_guard = match coordinator.begin_remote_llm_task(
                req.client_name.clone(),
                peer.ip().to_string(),
                req.project_name.clone(),
                item_label,
                "LLM",
                model_short,
                status_msg,
            ) {
                Ok(g) => g,
                Err(msg) => {
                    let _ = write_http_response(
                        &mut writer_stream,
                        "409 Conflict",
                        "text/plain",
                        msg.as_bytes(),
                    );
                    return;
                }
            };
            let snap = node.read().map(|g| g.clone()).unwrap_or_default();
            let hub_dir = crate::hf::cache::resolve_hf_hub_dir(snap.hf_home.as_deref());
            let cancel = llm_guard.cancel_flag();
            let res = if req.is_audio {
                crate::prompt_expand::expand_single_audio_prompt(
                    &req.local_llm,
                    &hub_dir,
                    snap.hf_token.as_deref(),
                    &req.item,
                    &cancel,
                )
            } else {
                crate::prompt_expand::expand_single_work_item_prompt(
                    &req.local_llm,
                    &hub_dir,
                    snap.hf_token.as_deref(),
                    None,
                    &req.item,
                    &cancel,
                )
            };
            match res {
                Ok(exp) => {
                    llm_guard.finish_ok(if req.is_audio {
                        "Expanded audio prompt"
                    } else {
                        "Expanded prompt"
                    });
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
                    llm_guard.finish_err(fail.summary.clone());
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
        ("POST", "/api/v1/story-character") => {
            let _ = writer_stream.set_write_timeout(Some(Duration::from_secs(900)));
            let max_bytes: u64 = 4 * 1024 * 1024;
            let body_bytes = match read_http_body_limited(&mut reader, &head, max_bytes) {
                Ok(b) => b,
                Err(_) => {
                    let _ = write_http_response(
                        &mut writer_stream,
                        "400 Bad Request",
                        "text/plain",
                        b"invalid or oversized story-character request body",
                    );
                    return;
                }
            };
            let Ok(mut req) = serde_json::from_slice::<RemoteStoryCharacterRequest>(&body_bytes)
            else {
                let _ = write_http_response(
                    &mut writer_stream,
                    "400 Bad Request",
                    "text/plain",
                    b"invalid JSON for story-character",
                );
                return;
            };
            // Never honor client-supplied executable paths, extra CLI flags, unbounded timeouts,
            // traversal paths, or flag-like model IDs.
            req.local_llm.server_bin = "llama-server".to_owned();
            req.local_llm.extra_args.clear();
            req.local_llm.startup_timeout_secs = req.local_llm.startup_timeout_secs.clamp(10, 300);
            req.local_llm.request_timeout_secs = req.local_llm.request_timeout_secs.clamp(15, 600);
            let write_secs = req
                .local_llm
                .request_timeout_secs
                .saturating_add(60)
                .max(300);
            let _ = writer_stream.set_write_timeout(Some(Duration::from_secs(write_secs)));
            req.story.sanitize();
            if let Err(msg) = sanitize_untrusted_llm_model_fields(
                &req.local_llm.model_id,
                req.local_llm.gguf_file.as_deref(),
                None,
            ) {
                let _ = write_http_response(
                    &mut writer_stream,
                    "400 Bad Request",
                    "text/plain",
                    msg.as_bytes(),
                );
                return;
            }
            let item_label = if req.story_name.trim().is_empty() {
                "Story".to_owned()
            } else {
                req.story_name.clone()
            };
            let model_short = req
                .local_llm
                .model_id
                .rsplit('/')
                .next()
                .filter(|s| !s.is_empty())
                .unwrap_or("Local LLM")
                .to_owned();
            let llm_guard = match coordinator.begin_remote_llm_task(
                req.client_name.clone(),
                peer.ip().to_string(),
                req.project_name.clone(),
                item_label.clone(),
                "LLM",
                model_short,
                "Synthesizing character shots from story...".to_owned(),
            ) {
                Ok(g) => g,
                Err(msg) => {
                    let _ = write_http_response(
                        &mut writer_stream,
                        "409 Conflict",
                        "text/plain",
                        msg.as_bytes(),
                    );
                    return;
                }
            };
            let snap = node.read().map(|g| g.clone()).unwrap_or_default();
            let hub_dir = crate::hf::cache::resolve_hf_hub_dir(snap.hf_home.as_deref());
            let cancel = llm_guard.cancel_flag();
            match crate::prompt_expand::synthesize_character_from_story(
                &req.local_llm,
                &hub_dir,
                snap.hf_token.as_deref(),
                &req.story,
                &item_label,
                &cancel,
            ) {
                Ok(synthesis) => {
                    llm_guard.finish_ok(format!(
                        "Synthesized {} story shot(s)",
                        synthesis.synthesized_shots
                    ));
                    let resp = RemoteStoryCharacterResponse {
                        ok: true,
                        synthesis: Some(synthesis),
                        summary: None,
                        details: None,
                    };
                    write_json_response(&mut writer_stream, "200 OK", &resp);
                }
                Err(fail) => {
                    llm_guard.finish_err(fail.summary.clone());
                    let resp = RemoteStoryCharacterResponse {
                        ok: false,
                        synthesis: None,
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
            let staging_dir =
                lan_server_staging_root().join(format!("stage-{}-{seq}", std::process::id()));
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
                let canon_ok = match (fs::canonicalize(&staging), fs::canonicalize(&file_path)) {
                    (Ok(staging_canon), Ok(file_canon)) => file_canon.starts_with(&staging_canon),
                    _ => false,
                };
                if !canon_ok {
                    let _ = write_http_response(
                        &mut writer_stream,
                        "404 Not Found",
                        "text/plain",
                        b"output file not found",
                    );
                    return;
                }
                match File::open(&file_path).and_then(|f| {
                    let meta = f.metadata()?;
                    if !meta.is_file() {
                        return Err(io::Error::new(io::ErrorKind::NotFound, "not a file"));
                    }
                    Ok((f, meta.len()))
                }) {
                    Ok((mut file, len)) => {
                        let _ = writer_stream.set_write_timeout(Some(Duration::from_secs(600)));
                        let (status_line, start_offset, send_len, extra_headers) = if let Some(
                            offset,
                        ) =
                            head.range_start
                        {
                            if offset >= len {
                                let resp = format!(
                                    "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{len}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
                                );
                                let _ = writer_stream.write_all(resp.as_bytes());
                                let _ = writer_stream.flush();
                                return;
                            }
                            let end = len - 1;
                            (
                                "206 Partial Content",
                                offset,
                                len - offset,
                                format!("Content-Range: bytes {offset}-{end}/{len}\r\n"),
                            )
                        } else {
                            ("200 OK", 0, len, String::new())
                        };
                        if start_offset > 0 && file.seek(SeekFrom::Start(start_offset)).is_err() {
                            let _ = write_http_response(
                                &mut writer_stream,
                                "500 Internal Server Error",
                                "text/plain",
                                b"failed seeking output file",
                            );
                            return;
                        }
                        let header = format!(
                            "HTTP/1.1 {status_line}\r\nContent-Type: application/octet-stream\r\nAccept-Ranges: bytes\r\n{extra_headers}Content-Length: {send_len}\r\nConnection: close\r\n\r\n"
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
            } else if let Some(prefix) = rest.strip_suffix("/cancel")
                && let Some((job_id, raw_item_id)) = prefix.split_once("/items/")
                && head.method == "POST"
            {
                let item_id = decode_url_component(raw_item_id);
                if coordinator.cancel_job_item(job_id, &item_id) {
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
                        b"job or item not found",
                    );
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

fn lan_server_staging_root() -> std::path::PathBuf {
    let base = std::env::temp_dir().join(format!("ligma-server-jobs-{}", std::process::id()));
    let _ = fs::create_dir_all(&base);
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&base, fs::Permissions::from_mode(0o700));
    }
    base
}

fn sweep_stale_staging_dirs(staging_root: &std::path::Path) {
    let Ok(entries) = fs::read_dir(staging_root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if name_str.starts_with("stage-") {
            let _ = fs::remove_dir_all(&path);
        } else if name_str.starts_with("ref-") {
            let _ = fs::remove_file(&path);
        }
    }
}

fn write_private_temp_file(path: &std::path::Path, bytes: &[u8]) -> io::Result<()> {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let mut f = opts.open(path)?;
    f.write_all(bytes)?;
    f.flush()
}

fn decode_url_component(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex_str) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(val) = u8::from_str_radix(hex_str, 16)
        {
            out.push(val);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}
