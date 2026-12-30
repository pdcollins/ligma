use std::process::Command;

#[cfg(target_os = "macos")]
use super::apple_silicon_gpu_budget_mb;
#[cfg(target_os = "macos")]
use super::detect::detect_macos_wired_limit_mb;
#[cfg(any(target_os = "macos", target_os = "windows"))]
use super::detect::detect_system_ram_mb;
#[cfg(target_os = "linux")]
use super::detect::sample_amd_rocm_sysfs_usage;

/// Live CPU / RAM / GPU / VRAM utilization snapshot sampled off the UI thread (#1).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SystemUsageSnapshot {
    pub sampled: bool,
    pub cpu_pct: f32,
    pub ram_used_mb: u64,
    pub ram_total_mb: u64,
    pub gpu_util_pct: Option<f32>,
    pub vram_used_mb: Option<u64>,
    pub vram_total_mb: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
pub struct CpuSample {
    #[cfg(target_os = "linux")]
    pub total: u64,
    #[cfg(target_os = "linux")]
    pub idle: u64,
}

#[cfg(target_os = "linux")]
pub fn parse_proc_meminfo(raw: &str) -> (u64, u64) {
    let mut total_kb = 0u64;
    let mut avail_kb = 0u64;
    for line in raw.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kb = rest
                .split_whitespace()
                .next()
                .and_then(|v| v.parse::<u64>().ok())
                .unwrap_or(0);
        }
    }
    let used_kb = total_kb.saturating_sub(avail_kb);
    (used_kb / 1024, total_kb / 1024)
}

#[cfg_attr(target_os = "macos", allow(dead_code))]
pub fn parse_nvidia_usage_csv(stdout: &str) -> Option<(f32, u64, u64)> {
    let line = stdout.lines().find(|l| !l.trim().is_empty())?;
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.len() < 3 {
        return None;
    }
    let util = parts[0].parse::<f32>().ok()?.clamp(0.0, 100.0);
    let used = parts[1].parse::<f64>().ok()? as u64;
    let total = parts[2].parse::<f64>().ok()? as u64;
    Some((util, used, total))
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub struct MacOsGpuSample {
    pub util_pct: Option<f32>,
    pub mem_used_mb: Option<u64>,
    pub mem_total_mb: Option<u64>,
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
fn extract_ioreg_dict_u64(dict: &str, key: &str) -> Option<u64> {
    if key.is_empty() {
        return None;
    }
    let mut rest = dict;
    while let Some(pos) = rest.find(key) {
        let before = &rest[..pos];
        let after_key = &rest[pos + key.len()..];
        let quoted_start = before.ends_with('"')
            && before[..before.len() - 1]
                .chars()
                .next_back()
                .is_none_or(|c| c == '{' || c == ',' || c.is_ascii_whitespace());
        if quoted_start
            && let Some(after_quote) = after_key.strip_prefix('"')
            && let Some(after_eq) = after_quote.trim_start().strip_prefix('=')
        {
            let val_str = after_eq.trim_start();
            let digits_len = val_str.bytes().take_while(|b| b.is_ascii_digit()).count();
            if digits_len > 0
                && let Ok(v) = val_str[..digits_len].parse::<u64>()
            {
                return Some(v);
            }
        }
        rest = after_key;
    }
    None
}

/// Parses `ioreg -r -c IOAccelerator -l -d 1 -w 0` output for Apple Silicon / macOS GPU
/// utilization (`Device Utilization %` / `Renderer Utilization %`) and GPU memory usage
/// (`In use system memory` / `Alloc system memory` / `vramUsedBytes`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn parse_macos_ioaccelerator_stats(stdout: &str) -> Option<MacOsGpuSample> {
    const PERF_KEY: &str = "\"PerformanceStatistics\"";
    let mut best_util: Option<f32> = None;
    let mut best_mem_used_mb: Option<u64> = None;
    let mut best_mem_total_mb: Option<u64> = None;

    let mut rest = stdout;
    while let Some(pos) = rest.find(PERF_KEY) {
        let after = &rest[pos + PERF_KEY.len()..];
        let Some(open) = after.find('{') else {
            break;
        };
        let body = &after[open..];
        let mut depth = 0usize;
        let mut close_idx = None;
        for (idx, b) in body.bytes().enumerate() {
            match b {
                b'{' => depth += 1,
                b'}' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        close_idx = Some(idx);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(close) = close_idx else {
            break;
        };
        let dict = &body[..=close];
        rest = &body[close + 1..];

        let util_pct = extract_ioreg_dict_u64(dict, "Device Utilization %")
            .or_else(|| extract_ioreg_dict_u64(dict, "Renderer Utilization %"))
            .map(|v| (v as f32).clamp(0.0, 100.0));

        let (mem_used_mb, mem_total_mb) =
            if let Some(vram_used) = extract_ioreg_dict_u64(dict, "vramUsedBytes") {
                let total_mb = extract_ioreg_dict_u64(dict, "vramFreeBytes")
                    .map(|free| vram_used.saturating_add(free) / (1024 * 1024));
                (Some(vram_used / (1024 * 1024)), total_mb)
            } else if let Some(in_use) = extract_ioreg_dict_u64(dict, "In use system memory")
                .or_else(|| extract_ioreg_dict_u64(dict, "Alloc system memory"))
            {
                (Some(in_use / (1024 * 1024)), None)
            } else {
                (None, None)
            };

        if let Some(util) = util_pct {
            best_util = Some(best_util.map_or(util, |prev| prev.max(util)));
        }
        if let Some(used_mb) = mem_used_mb
            && best_mem_used_mb.is_none_or(|prev| used_mb >= prev)
        {
            best_mem_used_mb = Some(used_mb);
            best_mem_total_mb = mem_total_mb;
        }
    }

    if best_util.is_none() && best_mem_used_mb.is_none() {
        return None;
    }
    Some(MacOsGpuSample {
        util_pct: best_util,
        mem_used_mb: best_mem_used_mb,
        mem_total_mb: best_mem_total_mb,
    })
}

/// Parses `vm_stat` output on macOS and returns active + wired + compressed memory in MiB.
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn parse_macos_vm_stat_used_mb(stdout: &str) -> Option<u64> {
    let mut page_size = 16384u64;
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
    saw_any.then(|| (active + wired + compressed).saturating_mul(page_size) / (1024 * 1024))
}

/// Parses `ps -A -o %cpu` output on macOS into host-normalized CPU utilization (`0.0..=100.0`).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn parse_macos_ps_cpu_pct(stdout: &str, logical_cpus: usize) -> Option<f32> {
    let mut sum = 0.0f32;
    let mut count = 0usize;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let parsed = trimmed
            .parse::<f32>()
            .or_else(|_| trimmed.replace(',', ".").parse::<f32>());
        if let Ok(val) = parsed
            && val.is_finite()
            && val >= 0.0
        {
            sum += val;
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    let cores = logical_cpus.max(1) as f32;
    Some((sum / cores).clamp(0.0, 100.0))
}

/// Samples current CPU, RAM, and GPU/VRAM usage. Always invoke off the Rune UI thread.
pub fn sample_system_usage(prev_cpu: &mut Option<CpuSample>) -> SystemUsageSnapshot {
    let mut snap = SystemUsageSnapshot {
        sampled: true,
        ..SystemUsageSnapshot::default()
    };

    #[cfg(target_os = "linux")]
    {
        if let Ok(stat) = std::fs::read_to_string("/proc/stat")
            && let Some(first) = stat.lines().next()
            && first.starts_with("cpu ")
        {
            let nums: Vec<u64> = first
                .split_whitespace()
                .skip(1)
                .filter_map(|v| v.parse::<u64>().ok())
                .collect();
            if nums.len() >= 4 {
                let idle = nums[3] + nums.get(4).copied().unwrap_or(0);
                let total: u64 = nums.iter().sum();
                if let Some(prev) = *prev_cpu {
                    let dt = total.saturating_sub(prev.total);
                    let di = idle.saturating_sub(prev.idle);
                    if dt > 0 {
                        snap.cpu_pct =
                            ((dt.saturating_sub(di)) as f32 / dt as f32 * 100.0).clamp(0.0, 100.0);
                    }
                }
                *prev_cpu = Some(CpuSample { total, idle });
            }
        }
        if let Ok(mem) = std::fs::read_to_string("/proc/meminfo") {
            let (used, total) = parse_proc_meminfo(&mem);
            snap.ram_used_mb = used;
            snap.ram_total_mb = total;
        }
    }

    #[cfg(target_os = "macos")]
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        let _ = prev_cpu;
        static MACOS_TOTAL_RAM_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        static MACOS_GPU_BUDGET_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        static MACOS_VM_STAT_UNAVAILABLE: AtomicBool = AtomicBool::new(false);
        static MACOS_PS_UNAVAILABLE: AtomicBool = AtomicBool::new(false);
        static MACOS_IOREG_UNAVAILABLE: AtomicBool = AtomicBool::new(false);

        let total_ram_mb = *MACOS_TOTAL_RAM_MB.get_or_init(detect_system_ram_mb);
        snap.ram_total_mb = total_ram_mb;

        if !MACOS_VM_STAT_UNAVAILABLE.load(Ordering::Relaxed) {
            match Command::new("vm_stat").output() {
                Ok(out) => {
                    if out.status.success()
                        && let Some(used_mb) =
                            parse_macos_vm_stat_used_mb(&String::from_utf8_lossy(&out.stdout))
                    {
                        snap.ram_used_mb = used_mb;
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    MACOS_VM_STAT_UNAVAILABLE.store(true, Ordering::Relaxed);
                }
                Err(_) => {}
            }
        }

        if !MACOS_PS_UNAVAILABLE.load(Ordering::Relaxed) {
            match Command::new("ps")
                .env("LC_ALL", "C")
                .args(["-A", "-o", "%cpu"])
                .output()
            {
                Ok(out) => {
                    if out.status.success() {
                        let logical_cpus = std::thread::available_parallelism()
                            .map(|n| n.get())
                            .unwrap_or(1);
                        if let Some(cpu_pct) = parse_macos_ps_cpu_pct(
                            &String::from_utf8_lossy(&out.stdout),
                            logical_cpus,
                        ) {
                            snap.cpu_pct = cpu_pct;
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    MACOS_PS_UNAVAILABLE.store(true, Ordering::Relaxed);
                }
                Err(_) => {}
            }
        }

        if !MACOS_IOREG_UNAVAILABLE.load(Ordering::Relaxed) {
            match Command::new("ioreg")
                .args(["-r", "-c", "IOAccelerator", "-l", "-d", "1", "-w", "0"])
                .output()
            {
                Ok(out) => {
                    if out.status.success()
                        && let Some(gpu) =
                            parse_macos_ioaccelerator_stats(&String::from_utf8_lossy(&out.stdout))
                    {
                        snap.gpu_util_pct = gpu.util_pct;
                        if let Some(used_mb) = gpu.mem_used_mb {
                            snap.vram_used_mb = Some(used_mb);
                            let budget_mb =
                                gpu.mem_total_mb.filter(|&t| t > 0).unwrap_or_else(|| {
                                    *MACOS_GPU_BUDGET_MB.get_or_init(|| {
                                        apple_silicon_gpu_budget_mb(
                                            total_ram_mb,
                                            detect_macos_wired_limit_mb(),
                                        )
                                    })
                                });
                            if budget_mb > 0 {
                                snap.vram_total_mb = Some(budget_mb);
                            }
                        }
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    MACOS_IOREG_UNAVAILABLE.store(true, Ordering::Relaxed);
                }
                Err(_) => {}
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        let _ = prev_cpu;
        static WIN_TOTAL_RAM_MB: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        snap.ram_total_mb = *WIN_TOTAL_RAM_MB.get_or_init(detect_system_ram_mb);
        let mut cmd = Command::new("powershell");
        crate::deps::configure_background_command(&mut cmd);
        cmd.args([
            "-NoProfile",
            "-Command",
            "$os=Get-CimInstance Win32_OperatingSystem; $cpu=(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average; Write-Output \"$($os.FreePhysicalMemory),$($os.TotalVisibleMemorySize),$([math]::Round([double]$cpu,1))\"",
        ]);
        if let Ok(out) = cmd.output()
            && out.status.success()
        {
            let text = String::from_utf8_lossy(&out.stdout);
            if let Some(line) = text.lines().find(|l| l.contains(',')) {
                let parts: Vec<&str> = line.split(',').map(str::trim).collect();
                if parts.len() >= 3
                    && let (Ok(free_kb), Ok(total_kb), Ok(cpu_pct)) = (
                        parts[0].parse::<u64>(),
                        parts[1].parse::<u64>(),
                        parts[2].parse::<f32>(),
                    )
                {
                    snap.ram_total_mb = total_kb / 1024;
                    snap.ram_used_mb = total_kb.saturating_sub(free_kb) / 1024;
                    snap.cpu_pct = cpu_pct.clamp(0.0, 100.0);
                }
            }
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "macos", target_os = "windows")))]
    {
        let _ = prev_cpu;
    }

    // Try NVIDIA GPU usage on platforms that support NVIDIA GPUs (skip macOS and cache
    // `NotFound` so non-NVIDIA machines do not spawn a missing binary every 500 ms).
    #[cfg(not(target_os = "macos"))]
    {
        use std::sync::atomic::{AtomicBool, Ordering};
        static NVIDIA_SMI_UNAVAILABLE: AtomicBool = AtomicBool::new(false);
        if !NVIDIA_SMI_UNAVAILABLE.load(Ordering::Relaxed) {
            match Command::new("nvidia-smi")
                .args([
                    "--query-gpu=utilization.gpu,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ])
                .output()
            {
                Ok(out) => {
                    if out.status.success()
                        && let Some((util, used, total)) =
                            parse_nvidia_usage_csv(&String::from_utf8_lossy(&out.stdout))
                    {
                        snap.gpu_util_pct = Some(util);
                        snap.vram_used_mb = Some(used);
                        snap.vram_total_mb = Some(total);
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    NVIDIA_SMI_UNAVAILABLE.store(true, Ordering::Relaxed);
                }
                Err(_) => {}
            }
        }
        #[cfg(target_os = "linux")]
        if snap.gpu_util_pct.is_none()
            && let Some((util, used, total)) = sample_amd_rocm_sysfs_usage()
        {
            snap.gpu_util_pct = Some(util);
            snap.vram_used_mb = Some(used);
            snap.vram_total_mb = Some(total);
        }
    }

    snap
}
