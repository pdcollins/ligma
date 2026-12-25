//! LAN hostname, IPv4 discovery, port availability, and OS firewall diagnostics.

use std::collections::BTreeSet;
use std::fs;
use std::net::{SocketAddr, TcpListener, UdpSocket};
use std::process::Command;

pub(crate) fn format_host_port_for_url(host: &str, port: u16) -> String {
    let trimmed = host.trim();
    if trimmed.contains(':') && !trimmed.starts_with('[') {
        format!("[{trimmed}]:{port}")
    } else {
        format!("{trimmed}:{port}")
    }
}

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
        let ufw_port_allowed = |txt: &str, p: u16, proto: &str| -> bool {
            let exact_proto = format!("{p}/{proto}");
            let exact_bare = p.to_string();
            txt.lines().any(|line| {
                let mut toks = line.split_whitespace();
                let Some(rule_target) = toks.next() else {
                    return false;
                };
                let target_matches =
                    rule_target.eq_ignore_ascii_case(&exact_proto) || rule_target == exact_bare;
                if !target_matches {
                    return false;
                }
                toks.any(|t| t.eq_ignore_ascii_case("ALLOW"))
            })
        };
        let check_firewalld = || -> (String, bool, Option<String>) {
            if let Ok(out) = Command::new("firewall-cmd").arg("--state").output()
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
        match Command::new("ufw").arg("status").output() {
            Ok(out) if out.status.success() => {
                let txt = String::from_utf8_lossy(&out.stdout);
                if txt.to_ascii_lowercase().contains("status: active") {
                    let tcp_ok = ufw_port_allowed(&txt, port, "tcp");
                    let udp_ok = ufw_port_allowed(&txt, discovery_port, "udp");
                    let ready = tcp_ok && udp_ok;
                    let cmd = (!ready).then(|| {
                        format!("sudo ufw allow {port}/tcp && sudo ufw allow {discovery_port}/udp")
                    });
                    ("ufw (active)".to_owned(), ready, cmd)
                } else {
                    ("ufw (inactive)".to_owned(), true, None)
                }
            }
            Ok(out) => {
                let stderr = String::from_utf8_lossy(&out.stderr).to_ascii_lowercase();
                if stderr.contains("root") || stderr.contains("permission") {
                    (
                        "ufw (requires sudo to inspect)".to_owned(),
                        false,
                        Some(format!(
                            "sudo ufw allow {port}/tcp && sudo ufw allow {discovery_port}/udp"
                        )),
                    )
                } else {
                    check_firewalld()
                }
            }
            Err(_) => check_firewalld(),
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
