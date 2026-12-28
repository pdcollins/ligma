use std::process::Command;

use super::{GpuBackend, HardwareProfile, HardwareTier};

struct KnownGpuSpec {
    pattern: &'static str,
    default_vram_mb: u64,
    supports_bf16: bool,
    supports_fp8: bool,
}

/// Static catalog of common consumer & workstation GPUs used to infer capabilities
/// when driver metadata is partial and to calibrate model VRAM compatibility warnings.
const GPU_CATALOG: &[KnownGpuSpec] = &[
    // NVIDIA Blackwell (sm_120)
    KnownGpuSpec {
        pattern: "5090",
        default_vram_mb: 32_768,
        supports_bf16: true,
        supports_fp8: true,
    },
    KnownGpuSpec {
        pattern: "5080",
        default_vram_mb: 16_384,
        supports_bf16: true,
        supports_fp8: true,
    },
    KnownGpuSpec {
        pattern: "5070 ti",
        default_vram_mb: 16_384,
        supports_bf16: true,
        supports_fp8: true,
    },
    KnownGpuSpec {
        pattern: "5070",
        default_vram_mb: 12_288,
        supports_bf16: true,
        supports_fp8: true,
    },
    // NVIDIA Ada Lovelace (sm_89)
    KnownGpuSpec {
        pattern: "4090",
        default_vram_mb: 24_576,
        supports_bf16: true,
        supports_fp8: true,
    },
    KnownGpuSpec {
        pattern: "4080",
        default_vram_mb: 16_384,
        supports_bf16: true,
        supports_fp8: true,
    },
    KnownGpuSpec {
        pattern: "4070 ti super",
        default_vram_mb: 16_384,
        supports_bf16: true,
        supports_fp8: true,
    },
    KnownGpuSpec {
        pattern: "4070",
        default_vram_mb: 12_288,
        supports_bf16: true,
        supports_fp8: true,
    },
    KnownGpuSpec {
        pattern: "4060 ti",
        default_vram_mb: 8_192,
        supports_bf16: true,
        supports_fp8: true,
    },
    KnownGpuSpec {
        pattern: "4060",
        default_vram_mb: 8_192,
        supports_bf16: true,
        supports_fp8: true,
    },
    // NVIDIA Ampere (sm_80 / sm_86 — native BF16 + TF32, no native FP8)
    KnownGpuSpec {
        pattern: "3090",
        default_vram_mb: 24_576,
        supports_bf16: true,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "3080 ti",
        default_vram_mb: 12_288,
        supports_bf16: true,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "3080",
        default_vram_mb: 10_240,
        supports_bf16: true,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "4080 super",
        default_vram_mb: 16_384,
        supports_bf16: true,
        supports_fp8: true,
    },
    KnownGpuSpec {
        pattern: "4070 ti",
        default_vram_mb: 12_288,
        supports_bf16: true,
        supports_fp8: true,
    },
    KnownGpuSpec {
        pattern: "4070 super",
        default_vram_mb: 12_288,
        supports_bf16: true,
        supports_fp8: true,
    },
    KnownGpuSpec {
        pattern: "3070 ti",
        default_vram_mb: 8_192,
        supports_bf16: true,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "3070",
        default_vram_mb: 8_192,
        supports_bf16: true,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "3060 ti",
        default_vram_mb: 8_192,
        supports_bf16: true,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "3060",
        default_vram_mb: 12_288,
        supports_bf16: true,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "l40s",
        default_vram_mb: 49_152,
        supports_bf16: true,
        supports_fp8: true,
    },
    KnownGpuSpec {
        pattern: "6000 ada",
        default_vram_mb: 49_152,
        supports_bf16: true,
        supports_fp8: true,
    },
    KnownGpuSpec {
        pattern: "a100",
        default_vram_mb: 81_920,
        supports_bf16: true,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "h100",
        default_vram_mb: 81_920,
        supports_bf16: true,
        supports_fp8: true,
    },
    KnownGpuSpec {
        pattern: "a6000",
        default_vram_mb: 49_152,
        supports_bf16: true,
        supports_fp8: false,
    },
    // NVIDIA Turing (sm_75 — FP16 only, no native BF16 tensor cores)
    KnownGpuSpec {
        pattern: "2080 ti",
        default_vram_mb: 11_264,
        supports_bf16: false,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "2080",
        default_vram_mb: 8_192,
        supports_bf16: false,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "2070",
        default_vram_mb: 8_192,
        supports_bf16: false,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "2060",
        default_vram_mb: 6_144,
        supports_bf16: false,
        supports_fp8: false,
    },
    // AMD RDNA3 / RDNA4 (ROCm)
    KnownGpuSpec {
        pattern: "7900 xtx",
        default_vram_mb: 24_576,
        supports_bf16: true,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "7900 xt",
        default_vram_mb: 20_480,
        supports_bf16: true,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "7900 gre",
        default_vram_mb: 16_384,
        supports_bf16: true,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "7800 xt",
        default_vram_mb: 16_384,
        supports_bf16: true,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "6900 xt",
        default_vram_mb: 16_384,
        supports_bf16: true,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "6800 xt",
        default_vram_mb: 16_384,
        supports_bf16: true,
        supports_fp8: false,
    },
    KnownGpuSpec {
        pattern: "9070 xt",
        default_vram_mb: 16_384,
        supports_bf16: true,
        supports_fp8: true,
    },
];

fn lookup_catalog(name: &str) -> Option<&'static KnownGpuSpec> {
    let lower = name.to_ascii_lowercase();
    GPU_CATALOG.iter().find(|spec| lower.contains(spec.pattern))
}

pub(super) fn classify_tier(backend: GpuBackend, vram_mb: u64) -> HardwareTier {
    if backend == GpuBackend::CpuOnly || vram_mb < 4_096 {
        HardwareTier::Unsupported
    } else if vram_mb < 10_000 {
        HardwareTier::LowVram
    } else if vram_mb < 19_000 {
        HardwareTier::MidVram
    } else if vram_mb < 30_000 {
        HardwareTier::HighVram
    } else {
        HardwareTier::Workstation
    }
}

impl HardwareProfile {
    pub fn vram_gb(&self) -> f32 {
        self.vram_mb as f32 / 1024.0
    }

    pub fn system_ram_gb(&self) -> f32 {
        self.system_ram_mb as f32 / 1024.0
    }

    /// Short human-readable hardware summary shown in Settings and tooltips.
    pub fn summary(&self) -> String {
        match &self.gpu_name {
            Some(name) if self.unified_memory => format!(
                "{name} · {:.0} GB unified RAM ({})",
                self.system_ram_gb(),
                self.backend.label()
            ),
            Some(name) => format!(
                "{name} · {:.0} GB VRAM / {:.0} GB RAM",
                self.vram_gb(),
                self.system_ram_gb()
            ),
            None => format!(
                "No supported GPU detected · {:.0} GB RAM",
                self.system_ram_gb()
            ),
        }
    }

    /// Returns a concise title-bar warning badge & tooltip explanation if this system has no
    /// GPU or is unlikely to run local diffusion models cleanly.
    pub fn title_bar_warning(&self) -> Option<(String, String)> {
        if self.backend == GpuBackend::CpuOnly {
            return Some((
                "No GPU detected".to_owned(),
                format!(
                    "{}. Local image/video diffusion requires an NVIDIA CUDA GPU, AMD ROCm GPU, or Apple Silicon Mac. Generation on CPU is unsupported or extremely slow.",
                    self.summary()
                ),
            ));
        }
        if self.vram_mb < 8_000 {
            return Some((
                format!("Low VRAM ({:.1} GB)", self.vram_gb()),
                format!(
                    "{}. Modern models (FLUX.2, Ideogram 4.6, Qwen-Image-Edit, Wan 2.2) generally require at least 8–12 GB VRAM with CPU offload.",
                    self.summary()
                ),
            ));
        }
        if !self.supports_bf16 && self.backend == GpuBackend::Cuda {
            return Some((
                "Legacy GPU (no BF16)".to_owned(),
                format!(
                    "{}. This GPU lacks native bfloat16 tensor cores; switch Precision to float16 in System Config for best compatibility.",
                    self.summary()
                ),
            ));
        }
        None
    }
}

/// Probes the local system's GPU, VRAM, compute capability, and host RAM.
/// Always run off the Rune UI thread.
pub fn detect_hardware() -> HardwareProfile {
    let system_ram_mb = detect_system_ram_mb();

    // 1. Try NVIDIA CUDA via `nvidia-smi` (Linux / cross-platform).
    if let Some(mut profile) = detect_nvidia_gpu(system_ram_mb) {
        profile.tier = classify_tier(profile.backend, profile.vram_mb);
        return profile;
    }

    // 2. Try macOS Apple Silicon (unified memory MPS).
    #[cfg(target_os = "macos")]
    if let Some(mut profile) = detect_apple_silicon(system_ram_mb) {
        profile.tier = classify_tier(profile.backend, profile.vram_mb);
        return profile;
    }

    // 3. Try Linux AMD ROCm (`rocm-smi` or sysfs VRAM).
    #[cfg(target_os = "linux")]
    if let Some(mut profile) = detect_amd_rocm_gpu(system_ram_mb) {
        profile.tier = classify_tier(profile.backend, profile.vram_mb);
        return profile;
    }

    HardwareProfile {
        backend: GpuBackend::CpuOnly,
        gpu_name: None,
        vram_mb: 0,
        system_ram_mb,
        compute_cap: None,
        supports_bf16: false,
        supports_fp8: false,
        unified_memory: false,
        tier: HardwareTier::Unsupported,
    }
}

pub(super) fn detect_system_ram_mb() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    let kb = rest
                        .split_whitespace()
                        .next()
                        .and_then(|n| n.parse::<u64>().ok())
                        .unwrap_or(0);
                    return kb / 1024;
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = Command::new("sysctl").args(["-n", "hw.memsize"]).output()
            && out.status.success()
        {
            let bytes = String::from_utf8_lossy(&out.stdout)
                .trim()
                .parse::<u64>()
                .unwrap_or(0);
            return bytes / (1024 * 1024);
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(out) = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory",
            ])
            .output()
            && out.status.success()
        {
            if let Ok(bytes) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>()
                && bytes > 0
            {
                return bytes / (1024 * 1024);
            }
        }
        if let Ok(out) = Command::new("wmic")
            .args(["ComputerSystem", "get", "TotalPhysicalMemory", "/value"])
            .output()
            && out.status.success()
        {
            for line in String::from_utf8_lossy(&out.stdout).lines() {
                if let Some(val) = line.trim().strip_prefix("TotalPhysicalMemory=")
                    && let Ok(bytes) = val.trim().parse::<u64>()
                    && bytes > 0
                {
                    return bytes / (1024 * 1024);
                }
            }
        }
    }
    0
}

fn detect_nvidia_gpu(system_ram_mb: u64) -> Option<HardwareProfile> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,compute_cap",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    parse_nvidia_smi_csv(&stdout, system_ram_mb)
}

pub fn parse_nvidia_smi_csv(stdout: &str, system_ram_mb: u64) -> Option<HardwareProfile> {
    let line = stdout.lines().find(|l| !l.trim().is_empty())?;
    let parts: Vec<&str> = line.split(',').map(str::trim).collect();
    if parts.is_empty() {
        return None;
    }
    let name = parts[0].to_owned();
    let catalog = lookup_catalog(&name);
    let vram_mb = parts
        .get(1)
        .and_then(|s| s.parse::<u64>().ok())
        .or_else(|| catalog.map(|c| c.default_vram_mb))
        .unwrap_or(0);
    let compute_cap = parts.get(2).and_then(|s| {
        let (maj, min) = s.split_once('.')?;
        Some((maj.parse::<u32>().ok()?, min.parse::<u32>().ok()?))
    });
    let (supports_bf16, supports_fp8) = match compute_cap {
        Some((maj, min)) => (maj >= 8, maj > 8 || (maj == 8 && min >= 9)),
        None => catalog
            .map(|c| (c.supports_bf16, c.supports_fp8))
            .unwrap_or((false, false)),
    };
    Some(HardwareProfile {
        backend: GpuBackend::Cuda,
        gpu_name: Some(name),
        vram_mb,
        system_ram_mb,
        compute_cap,
        supports_bf16,
        supports_fp8,
        unified_memory: false,
        tier: classify_tier(GpuBackend::Cuda, vram_mb),
    })
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub fn apple_silicon_gpu_budget_mb(system_ram_mb: u64, wired_limit_mb: Option<u64>) -> u64 {
    if let Some(limit) = wired_limit_mb
        && limit > 0
    {
        return if system_ram_mb > 0 {
            limit.min(system_ram_mb)
        } else {
            limit
        };
    }
    // macOS Metal defaults to allowing ~75% of unified memory to be wired for GPU workloads.
    (system_ram_mb * 3) / 4
}

#[cfg(target_os = "macos")]
pub(super) fn detect_macos_wired_limit_mb() -> Option<u64> {
    let out = Command::new("sysctl")
        .args(["-n", "iogpu.wired_limit_mb"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let mb = String::from_utf8_lossy(&out.stdout)
        .trim()
        .parse::<u64>()
        .ok()?;
    (mb > 0).then_some(mb)
}

#[cfg(target_os = "macos")]
fn detect_apple_silicon(system_ram_mb: u64) -> Option<HardwareProfile> {
    let out = Command::new("sysctl")
        .args(["-n", "machdep.cpu.brand_string"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let brand = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if !brand.contains("Apple") {
        return None;
    }
    let usable_vram_mb = apple_silicon_gpu_budget_mb(system_ram_mb, detect_macos_wired_limit_mb());
    let is_m1 = brand.contains("M1");
    Some(HardwareProfile {
        backend: GpuBackend::Mps,
        gpu_name: Some(brand),
        vram_mb: usable_vram_mb,
        system_ram_mb,
        compute_cap: None,
        supports_bf16: !is_m1,
        supports_fp8: false,
        unified_memory: true,
        tier: classify_tier(GpuBackend::Mps, usable_vram_mb),
    })
}

/// Header-aware parser for `rocm-smi --showproductname --showmeminfo vram --csv`.
#[cfg(any(target_os = "linux", test))]
pub fn parse_rocm_smi_csv(stdout: &str, system_ram_mb: u64) -> Option<HardwareProfile> {
    let mut lines = stdout.lines().filter(|l| !l.trim().is_empty());
    let header_line = lines.next()?;
    let headers: Vec<String> = header_line
        .split(',')
        .map(|h| h.trim().to_ascii_lowercase())
        .collect();
    let name_col = headers
        .iter()
        .position(|h| {
            h.contains("card series") || h.contains("card model") || h.contains("product")
        })
        .or_else(|| headers.iter().position(|h| h.contains("name")));
    let vram_col = headers
        .iter()
        .position(|h| h.contains("vram total") && h.contains("memory"));

    let mut gpu_name = None;
    let mut vram_mb = 0u64;
    for line in lines {
        let cols: Vec<&str> = line.split(',').map(str::trim).collect();
        if gpu_name.is_none()
            && let Some(idx) = name_col
            && let Some(val) = cols.get(idx)
            && !val.is_empty()
            && val.parse::<u64>().is_err()
        {
            gpu_name = Some((*val).to_owned());
        }
        if vram_mb == 0 {
            if let Some(idx) = vram_col
                && let Some(val) = cols.get(idx)
                && let Ok(bytes) = val.parse::<u64>()
                && bytes > 512 * 1024 * 1024
            {
                vram_mb = bytes / (1024 * 1024);
            } else {
                for col in &cols {
                    if let Ok(bytes) = col.parse::<u64>()
                        && bytes > 512 * 1024 * 1024
                    {
                        vram_mb = bytes / (1024 * 1024);
                        break;
                    }
                }
            }
        }
    }
    let name = gpu_name?;
    let catalog = lookup_catalog(&name);
    if vram_mb == 0 {
        vram_mb = catalog.map(|c| c.default_vram_mb).unwrap_or(0);
    }
    Some(HardwareProfile {
        backend: GpuBackend::Rocm,
        gpu_name: Some(name),
        vram_mb,
        system_ram_mb,
        compute_cap: None,
        supports_bf16: catalog.map(|c| c.supports_bf16).unwrap_or(true),
        supports_fp8: catalog.map(|c| c.supports_fp8).unwrap_or(false),
        unified_memory: false,
        tier: classify_tier(GpuBackend::Rocm, vram_mb),
    })
}

#[cfg(target_os = "linux")]
fn detect_amd_rocm_sysfs_vram_mb() -> Option<u64> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    let mut best_mb = 0u64;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !name_str.starts_with("card") || name_str.contains('-') {
            continue;
        }
        let dev = entry.path().join("device");
        let vendor = std::fs::read_to_string(dev.join("vendor")).unwrap_or_default();
        if !vendor.trim().eq_ignore_ascii_case("0x1002") {
            continue;
        }
        if let Ok(raw) = std::fs::read_to_string(dev.join("mem_info_vram_total"))
            && let Ok(bytes) = raw.trim().parse::<u64>()
        {
            best_mb = best_mb.max(bytes / (1024 * 1024));
        }
    }
    (best_mb >= 512).then_some(best_mb)
}

#[cfg(target_os = "linux")]
pub(super) fn sample_amd_rocm_sysfs_usage() -> Option<(f32, u64, u64)> {
    let entries = std::fs::read_dir("/sys/class/drm").ok()?;
    for entry in entries.flatten() {
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if !name_str.starts_with("card") || name_str.contains('-') {
            continue;
        }
        let dev = entry.path().join("device");
        let vendor = std::fs::read_to_string(dev.join("vendor")).unwrap_or_default();
        if !vendor.trim().eq_ignore_ascii_case("0x1002") {
            continue;
        }
        let total = std::fs::read_to_string(dev.join("mem_info_vram_total"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|b| b / (1024 * 1024))
            .unwrap_or(0);
        let used = std::fs::read_to_string(dev.join("mem_info_vram_used"))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .map(|b| b / (1024 * 1024))
            .unwrap_or(0);
        let util = std::fs::read_to_string(dev.join("gpu_busy_percent"))
            .ok()
            .and_then(|s| s.trim().parse::<f32>().ok())
            .unwrap_or(0.0);
        if total >= 512 {
            return Some((util.clamp(0.0, 100.0), used, total));
        }
    }
    None
}

#[cfg(target_os = "linux")]
fn detect_amd_rocm_gpu(system_ram_mb: u64) -> Option<HardwareProfile> {
    if let Ok(out) = Command::new("rocm-smi")
        .args(["--showproductname", "--showmeminfo", "vram", "--csv"])
        .output()
        && out.status.success()
        && let Some(mut hw) =
            parse_rocm_smi_csv(&String::from_utf8_lossy(&out.stdout), system_ram_mb)
    {
        if hw.vram_mb == 0
            && let Some(mb) = detect_amd_rocm_sysfs_vram_mb()
        {
            hw.vram_mb = mb;
            hw.tier = classify_tier(GpuBackend::Rocm, mb);
        }
        return Some(hw);
    }
    let vram_mb = detect_amd_rocm_sysfs_vram_mb()?;
    Some(HardwareProfile {
        backend: GpuBackend::Rocm,
        gpu_name: Some("AMD ROCm GPU".to_owned()),
        vram_mb,
        system_ram_mb,
        compute_cap: None,
        supports_bf16: true,
        supports_fp8: false,
        unified_memory: false,
        tier: classify_tier(GpuBackend::Rocm, vram_mb),
    })
}
