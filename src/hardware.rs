//! Cross-platform hardware detection (GPU, VRAM, compute capability, system RAM),
//! common GPU capability catalog, and queue-time settings compatibility evaluator.
//! Always invoke `detect_hardware()` off the Rune UI thread.

use serde::{Deserialize, Serialize};
use std::process::Command;

use crate::project::{DTypeMode, ModelAdapter, OffloadMode, QuantizationMode, SystemConfig};
use crate::queue::PlannedStep;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GpuBackend {
    Cuda,
    Rocm,
    Mps,
    CpuOnly,
}

impl GpuBackend {
    pub fn label(self) -> &'static str {
        match self {
            GpuBackend::Cuda => "NVIDIA CUDA",
            GpuBackend::Rocm => "AMD ROCm",
            GpuBackend::Mps => "Apple Silicon MPS",
            GpuBackend::CpuOnly => "CPU Only (No GPU)",
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareTier {
    #[default]
    Unsupported,
    LowVram,     // < 10 GB
    MidVram,     // 10–16 GB (e.g. RTX 3060 12G, RTX 3080 Ti 12G, RTX 4070/4080 16G)
    HighVram,    // 20–24 GB (e.g. RTX 3090, RTX 4090, RX 7900 XTX, 32 GB Apple Silicon)
    Workstation, // >= 32 GB (e.g. RTX 5090 32G, A6000, 64+ GB Apple Silicon)
}

impl HardwareTier {
    pub fn label(self) -> &'static str {
        match self {
            HardwareTier::Unsupported => "Unsupported / CPU-only",
            HardwareTier::LowVram => "Low VRAM (<10 GB)",
            HardwareTier::MidVram => "Mid VRAM (10–16 GB)",
            HardwareTier::HighVram => "High VRAM (20–24 GB)",
            HardwareTier::Workstation => "Workstation (32+ GB)",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HardwareProfile {
    pub backend: GpuBackend,
    pub gpu_name: Option<String>,
    pub vram_mb: u64,
    pub system_ram_mb: u64,
    pub compute_cap: Option<(u32, u32)>,
    pub supports_bf16: bool,
    pub supports_fp8: bool,
    pub unified_memory: bool,
    pub tier: HardwareTier,
}

impl Default for HardwareProfile {
    fn default() -> Self {
        Self {
            backend: GpuBackend::CpuOnly,
            gpu_name: None,
            vram_mb: 0,
            system_ram_mb: 0,
            compute_cap: None,
            supports_bf16: false,
            supports_fp8: false,
            unified_memory: false,
            tier: HardwareTier::Unsupported,
        }
    }
}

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

fn classify_tier(backend: GpuBackend, vram_mb: u64) -> HardwareTier {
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

fn detect_system_ram_mb() -> u64 {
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
fn detect_macos_wired_limit_mb() -> Option<u64> {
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
fn sample_amd_rocm_sysfs_usage() -> Option<(f32, u64, u64)> {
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WarningSeverity {
    Warning,
    Critical,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreflightWarning {
    pub severity: WarningSeverity,
    pub scope: String,
    pub title: String,
    pub suggestion: String,
}

fn is_prequantized_bnb_repo(lower_model: &str) -> bool {
    lower_model.contains("-bnb")
        || lower_model.contains("_bnb")
        || lower_model.contains("bitsandbytes")
}

/// Evaluates whether the planned work items and `SystemConfig` are likely to succeed on `hw`.
/// Returns an empty vector when settings look healthy for the detected hardware.
pub fn evaluate_queue_compatibility(
    hw: &HardwareProfile,
    system: &SystemConfig,
    steps: &[PlannedStep],
) -> Vec<PreflightWarning> {
    let mut warnings = Vec::new();
    let has_gpu_work = steps.iter().any(|s| {
        if s.item.adapter == ModelAdapter::VideoPostProcess {
            s.item.tuning.post_process.needs_gpu()
                || (s.item.audio.enabled && s.item.audio.effective_adapter() != ModelAdapter::Mock)
        } else {
            !matches!(
                s.item.adapter,
                ModelAdapter::VideoConcat | ModelAdapter::Mock
            ) || (s.item.kind == crate::project::WorkItemKind::VideoGenerate
                && s.item.audio.enabled
                && s.item.audio.effective_adapter() != ModelAdapter::Mock)
        }
    });

    // Required-input checks (checked even for CPU-only VideoConcat items).
    for step in steps {
        let item = &step.item;
        let scope = item.name.clone();
        let lower_model = item.model_id.to_ascii_lowercase();
        match item.adapter {
            ModelAdapter::VideoConcat => {
                let has_clip = step
                    .resolved_inputs
                    .iter()
                    .any(|inp| inp.role == crate::project::InputRole::VideoClip);
                if !has_clip {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope,
                        title: "Video Concat has no video clips attached".to_owned(),
                        suggestion: "Attach at least one Video Clip (drag a video item or output onto this Concat item in the project tree).".to_owned(),
                    });
                }
            }
            ModelAdapter::Story => {}
            ModelAdapter::LoraTrain => {
                let target = crate::models::lora_train_target_adapter(&item.model_id);
                if target.is_none() {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope: scope.clone(),
                        title: format!(
                            "Base model `{}` is not supported for built-in LoRA training yet",
                            if item.model_id.trim().is_empty() {
                                "<none>"
                            } else {
                                item.model_id.as_str()
                            }
                        ),
                        suggestion: "Select a cached trainable base checkpoint: FLUX.2-klein (base-9B/base-4B), FLUX.1-dev, Z-Image, Qwen-Image, or SDXL.".to_owned(),
                    });
                } else if crate::models::is_lora_train_distilled_checkpoint(&item.model_id) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "`{}` is a step-distilled checkpoint — undistilled base recommended for LoRA training",
                            item.model_id
                        ),
                        suggestion: "For best identity retention and stability, train on an undistilled base checkpoint (e.g. FLUX.2-klein-base-9B, FLUX.1-dev, Z-Image, Qwen-Image, or SDXL base).".to_owned(),
                    });
                }
                let training_imgs: Vec<&crate::queue::ResolvedInput> = step
                    .resolved_inputs
                    .iter()
                    .filter(|inp| {
                        matches!(
                            inp.role,
                            crate::project::InputRole::TrainingSample
                                | crate::project::InputRole::Reference
                        )
                    })
                    .collect();
                if training_imgs.is_empty() {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope: scope.clone(),
                        title: "LoRA Trainer has no training images attached".to_owned(),
                        suggestion: "Attach training images from Assets, Outputs, OS files, or upstream Image work items (10–30 varied images recommended for characters).".to_owned(),
                    });
                } else {
                    for inp in &training_imgs {
                        if !crate::project::is_image_path(&inp.path) {
                            warnings.push(PreflightWarning {
                                severity: WarningSeverity::Critical,
                                scope: scope.clone(),
                                title: format!(
                                    "LoRA training input `{}` is not an image file",
                                    inp.path
                                ),
                                suggestion: "Attach image files (.png, .jpg, .jpeg, .webp) for image LoRA training.".to_owned(),
                            });
                        }
                    }
                    if training_imgs.len() < 5 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "Small LoRA dataset ({} image{})",
                                training_imgs.len(),
                                if training_imgs.len() == 1 { "" } else { "s" }
                            ),
                            suggestion: "LoRAs train best with 10–30 varied images (angles, expressions, lighting, crops). Small datasets can overfit quickly—consider fewer steps or generating extra angles first.".to_owned(),
                        });
                    }
                }
                if item.tuning.lora_train.trigger_word.trim().is_empty() {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "No LoRA trigger word configured".to_owned(),
                        suggestion: "Set a unique rare trigger token (e.g. `ohwx`) in LoRA Training settings so downstream prompts can invoke the trained concept cleanly.".to_owned(),
                    });
                }
            }
            ModelAdapter::VideoPostProcess => {
                if step.resolved_inputs.is_empty() {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope: scope.clone(),
                        title: "Video Post-Process has no input video attached".to_owned(),
                        suggestion: "Attach one or more video clips (drag videos from Outputs, Assets, or upstream Video/Concat work items, or click + Browse...).".to_owned(),
                    });
                } else {
                    for inp in &step.resolved_inputs {
                        if !crate::project::is_video_path(&inp.path) {
                            warnings.push(PreflightWarning {
                                severity: WarningSeverity::Critical,
                                scope: scope.clone(),
                                title: format!(
                                    "Video Post-Process input `{}` is not a video file",
                                    inp.path
                                ),
                                suggestion: "Attach video clips (.mp4, .mov, .mkv, .webm, .avi, .m4v) instead of images or audio files.".to_owned(),
                            });
                        }
                    }
                }
                let pp = &item.tuning.post_process;
                if pp.upscale.enabled
                    && pp.upscale.engine == crate::project::UpscaleEngine::CustomSpandrel
                    && pp
                        .upscale
                        .custom_model_repo
                        .as_deref()
                        .is_none_or(|s| s.trim().is_empty())
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope,
                        title: "Custom Spandrel upscaler selected without a model repo or path".to_owned(),
                        suggestion: "Choose a cached Post-Processing checkpoint or enter a Hugging Face repo ID / .safetensors path in Tuning -> Spatial Upscaling.".to_owned(),
                    });
                }
            }
            ModelAdapter::QwenImageEdit => {
                if step.resolved_inputs.is_empty() {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope,
                        title: "Qwen-Image-Edit requires at least one reference image".to_owned(),
                        suggestion: "Attach a reference image or upstream output to edit, or switch to Qwen-Image / FLUX for text-to-image.".to_owned(),
                    });
                }
            }
            ModelAdapter::Wan22 | ModelAdapter::HunyuanVideo | ModelAdapter::CogVideoX => {
                let is_i2v_only = (lower_model.contains("-i2v") || lower_model.contains("_i2v"))
                    && !lower_model.contains("ti2v");
                if is_i2v_only && step.resolved_inputs.is_empty() {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope,
                        title: format!("`{}` is an Image-to-Video checkpoint and requires a starting frame", item.model_id),
                        suggestion: "Attach a First Frame image (from Assets or an upstream Image item), or switch to a T2V/TI2V checkpoint.".to_owned(),
                    });
                }
            }
            ModelAdapter::HunyuanFoley
                if item.kind == crate::project::WorkItemKind::AudioGenerate =>
            {
                let has_video = step.resolved_inputs.iter().any(|inp| {
                    inp.role == crate::project::InputRole::VideoClip
                        || crate::project::is_video_path(&inp.path)
                });
                if !has_video {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope,
                        title: "HunyuanVideo-Foley requires a video clip input".to_owned(),
                        suggestion: "Attach a Video Clip input (from Assets or an upstream Video item), or switch to a text-to-audio model such as AudioLDM 2, Stable Audio, MusicGen, MMAudio, TangoFlux, or Bark.".to_owned(),
                    });
                }
            }
            _ => {}
        }
    }

    if !has_gpu_work {
        return warnings;
    }

    let vram_gb = hw.vram_mb as f32 / 1024.0;
    let ram_gb = hw.system_ram_mb as f32 / 1024.0;

    // Global hardware checks.
    if hw.backend == GpuBackend::CpuOnly {
        let requires_heavy_gpu = steps.iter().any(|s| {
            if s.item.adapter == ModelAdapter::VideoPostProcess {
                s.item.tuning.post_process.needs_diffusion_vsr()
                    || (s.item.audio.enabled
                        && s.item.audio.effective_adapter() != ModelAdapter::Mock)
            } else {
                !matches!(
                    s.item.adapter,
                    ModelAdapter::VideoConcat | ModelAdapter::Mock
                ) || (s.item.kind == crate::project::WorkItemKind::VideoGenerate
                    && s.item.audio.enabled
                    && s.item.audio.effective_adapter() != ModelAdapter::Mock)
            }
        });
        if requires_heavy_gpu {
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Critical,
                scope: "Hardware".to_owned(),
                title: "No supported GPU detected (CPU-only)".to_owned(),
                suggestion: "Running diffusion models on CPU is unsupported or takes hours. Install NVIDIA CUDA drivers, AMD ROCm, or run on Apple Silicon.".to_owned(),
            });
        } else {
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Warning,
                scope: "Hardware".to_owned(),
                title: "No supported GPU detected — neural post-processing will run on CPU".to_owned(),
                suggestion: "Spandrel SR, RIFE, and Face Restoration work on CPU but run significantly slower. For instant CPU speed, use Quick Polish (No AI Download) or run on a CUDA/ROCm/MPS machine.".to_owned(),
            });
        }
    } else if system.dtype == DTypeMode::Bfloat16 && !hw.supports_bf16 {
        warnings.push(PreflightWarning {
            severity: WarningSeverity::Warning,
            scope: "System Config".to_owned(),
            title: format!(
                "bfloat16 selected on GPU without native BF16 ({})",
                hw.gpu_name.as_deref().unwrap_or("GPU")
            ),
            suggestion: "Switch Precision to float16 in System Config to avoid slow software fallback or NaN artifacts.".to_owned(),
        });
    }
    if matches!(hw.backend, GpuBackend::Mps | GpuBackend::Rocm)
        && system.quantization == QuantizationMode::BnbNf4
    {
        let target = if hw.backend == GpuBackend::Rocm {
            "AMD ROCm"
        } else {
            "Apple Silicon MPS"
        };
        warnings.push(PreflightWarning {
            severity: WarningSeverity::Critical,
            scope: "System Config".to_owned(),
            title: format!(
                "4-bit NF4 (bitsandbytes) is NVIDIA CUDA-only and unsupported on {target}"
            ),
            suggestion: "Switch Quantization to None (full BF16/FP16) or GGUF in System Config."
                .to_owned(),
        });
    }
    if hw.backend != GpuBackend::Mps && system.device == crate::project::DeviceMode::Mlx {
        warnings.push(PreflightWarning {
            severity: WarningSeverity::Critical,
            scope: "System Config".to_owned(),
            title: "MLX backend requires an Apple Silicon Mac".to_owned(),
            suggestion: "Switch Device to Auto or CUDA/CPU in System Config.".to_owned(),
        });
    }
    if hw.backend != GpuBackend::Mps
        && matches!(
            system.quantization,
            QuantizationMode::Mlx4Bit | QuantizationMode::Mlx8Bit
        )
    {
        warnings.push(PreflightWarning {
            severity: WarningSeverity::Critical,
            scope: "System Config".to_owned(),
            title: format!(
                "{} quantization requires Apple Silicon (MLX)",
                system.quantization.label()
            ),
            suggestion: "Switch Quantization to None, GGUF, or 4-bit NF4 (CUDA) in System Config."
                .to_owned(),
        });
    }

    // Local LLM / Vision LLM configuration checks.
    // Note: when `local_llm.enabled` is false, Phase 1 expansion is cleanly bypassed at runtime
    // (no Critical catch-22 blocking the run).
    let any_expand = steps.iter().any(|s| {
        s.item.expand_prompt
            || (s.item.kind == crate::project::WorkItemKind::VideoGenerate
                && s.item.audio.enabled
                && s.item.audio.expand_prompt)
    });
    if any_expand && system.local_llm.enabled {
        if system.local_llm.model_id.trim().is_empty() {
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Critical,
                scope: "Local LLM".to_owned(),
                title: "Local LLM is enabled, but no GGUF model is selected".to_owned(),
                suggestion: "Pick a cached GGUF model in System Config -> Local LLM Prompt Expansion, or disable Local LLM.".to_owned(),
            });
        } else {
            let llm_lower = system.local_llm.model_id.to_ascii_lowercase();
            let is_large_llm = llm_lower.contains("35b")
                || llm_lower.contains("32b")
                || llm_lower.contains("70b")
                || llm_lower.contains("72b");
            if is_large_llm
                && vram_gb < 20.0
                && !hw.unified_memory
                && system
                    .local_llm
                    .gpu_layers
                    .trim()
                    .eq_ignore_ascii_case("all")
            {
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Warning,
                    scope: "Local LLM".to_owned(),
                    title: format!(
                        "`{}` with `-ngl all` may exceed {:.0} GB VRAM",
                        system.local_llm.model_id, vram_gb
                    ),
                    suggestion: "Set GPU Layers (-ngl) to a partial number (e.g. 20–30) or `auto` in System Config so llama-server splits layers across VRAM and system RAM.".to_owned(),
                });
            }
        }
    }
    let any_vision_needed = system.vision_llm.enabled
        && steps.iter().any(|s| {
            !s.resolved_inputs.is_empty()
                && s.character_shot_id.is_none()
                && !s.item.is_video_post_process()
                && !matches!(
                    s.item.kind,
                    crate::project::WorkItemKind::VideoConcat
                        | crate::project::WorkItemKind::AudioGenerate
                        | crate::project::WorkItemKind::CharacterDataset
                        | crate::project::WorkItemKind::Story
                )
        });
    if any_vision_needed && system.vision_llm.model_id.trim().is_empty() {
        warnings.push(PreflightWarning {
            severity: WarningSeverity::Critical,
            scope: "Vision LLM".to_owned(),
            title: "Vision LLM (Image-to-Text) is enabled, but no Vision GGUF model is selected"
                .to_owned(),
            suggestion: "Select a Vision-Language GGUF model (with mmproj) in System Config, or disable Vision LLM.".to_owned(),
        });
    }

    // Per-work-item model vs VRAM / RAM / dimension checks.
    for step in steps {
        let item = &step.item;
        let scope = item.name.clone();
        let lower_model = item.model_id.to_ascii_lowercase();
        let is_gguf = lower_model.contains("gguf") || system.quantization == QuantizationMode::Gguf;
        let adapter_nf4_ok = crate::models::adapter_supports_bnb_nf4(item.adapter, &item.model_id);
        let is_nf4 = system.quantization == QuantizationMode::BnbNf4
            && hw.backend == GpuBackend::Cuda
            && adapter_nf4_ok;
        let is_mlx_effective = hw.backend == GpuBackend::Mps
            && !is_gguf
            && (crate::models::is_mlx_repo_id(&item.model_id)
                || system.device == crate::project::DeviceMode::Mlx
                || matches!(
                    system.quantization,
                    QuantizationMode::Mlx4Bit | QuantizationMode::Mlx8Bit
                ));
        let pixels = (item.tuning.width as u64) * (item.tuning.height as u64);

        if system.quantization == QuantizationMode::BnbNf4
            && hw.backend == GpuBackend::Cuda
            && !adapter_nf4_ok
            && matches!(
                item.adapter,
                ModelAdapter::Flux2KleinKv
                    | ModelAdapter::QwenImage
                    | ModelAdapter::QwenImageEdit
                    | ModelAdapter::ZImage
                    | ModelAdapter::LtxVideo
                    | ModelAdapter::HunyuanVideo
                    | ModelAdapter::CogVideoX
                    | ModelAdapter::Wan22
                    | ModelAdapter::MiniMaxH3
            )
        {
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Warning,
                scope: scope.clone(),
                title: format!(
                    "4-bit NF4 (bitsandbytes) is not implemented for {} and will be ignored",
                    item.adapter.label()
                ),
                suggestion:
                    "Use Offload Mode (Sequential CPU / Group Leaf) or a GGUF/FP8 variant to fit in VRAM."
                        .to_owned(),
            });
        }

        if hw.backend == GpuBackend::Mps && is_prequantized_bnb_repo(&lower_model) {
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Critical,
                scope: scope.clone(),
                title: format!(
                    "`{}` is pre-quantized with bitsandbytes (CUDA-only) and cannot run on Apple Silicon MPS",
                    item.model_id
                ),
                suggestion: "Select the standard BF16/FP16 Diffusers checkpoint (or a GGUF variant where supported) instead.".to_owned(),
            });
        }
        if hw.backend != GpuBackend::Mps
            && (crate::models::is_mlx_repo_id(&item.model_id)
                || item.adapter == ModelAdapter::MlxAudio)
        {
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Critical,
                scope: scope.clone(),
                title: format!(
                    "`{}` is an Apple Silicon MLX model and cannot run on {}",
                    item.model_id,
                    hw.backend.label()
                ),
                suggestion:
                    "Select a PyTorch/Diffusers or GGUF checkpoint for this GPU, or run this project on an Apple Silicon Mac."
                        .to_owned(),
            });
        }

        match item.adapter {
            ModelAdapter::Flux3Klein => {
                // Full BF16 weights ~20.3 GB (5.6B transformer ~11.1 GB + Qwen3-VL-4B ~8.9 GB + VAE ~0.3 GB).
                let is_mlx = hw.backend == GpuBackend::Mps
                    && (crate::models::is_mlx_repo_id(&item.model_id)
                        || system.device == crate::project::DeviceMode::Mlx
                        || matches!(
                            system.quantization,
                            QuantizationMode::Mlx4Bit | QuantizationMode::Mlx8Bit
                        ));
                let is_gguf = lower_model.contains("gguf");
                let is_fp8 = lower_model.contains("fp8");
                if hw.backend != GpuBackend::CpuOnly && !is_mlx && !is_gguf && !is_fp8 && !is_nf4 {
                    if system.offload_mode == OffloadMode::None && vram_gb < 24.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.3 Image Klein BF16 without offload needs ~22–28 GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: if hw.backend == GpuBackend::Mps {
                                "Enable Staged Unload or switch Device to MLX (with 4-bit/8-bit MLX quantization) in System Config.".to_owned()
                            } else {
                                "Set Offload Mode to Model CPU / Sequential CPU in System Config (or use a GGUF/FP8 variant).".to_owned()
                            },
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu && vram_gb < 14.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.3 Image Klein BF16 (~11.1 GB transformer) may be tight on {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "On 8–12 GB GPUs, use a GGUF/FP8 variant or Sequential CPU offload.".to_owned(),
                        });
                    }
                }
                if is_fp8 && hw.backend != GpuBackend::CpuOnly && !hw.supports_fp8 {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "FP8 checkpoint selected on GPU without native FP8 tensor cores".to_owned(),
                        suggestion: "Ampere (RTX 30xx) and older GPUs lack native FP8; prefer BF16 with offload or GGUF.".to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "FLUX.3 Image Klein requires width and height divisible by 16 (e.g. 1024x1024, 1280x720).".to_owned(),
                    });
                }
                if item.tuning.steps > 32 && !lower_model.contains("base") {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "FLUX.3 Image Klein is step-distilled for 16 steps (currently {})",
                            item.tuning.steps
                        ),
                        suggestion: "Distilled FLUX.3 Image Klein converges in 16 steps; use flux-3-image-klein-base for 50-step CFG sampling.".to_owned(),
                    });
                }
                let ref_count = item
                    .inputs
                    .iter()
                    .filter(|inp| inp.role() != crate::project::InputRole::Lora)
                    .count();
                if ref_count > 10 {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "FLUX.3 Image Klein supports at most 10 reference images ({ref_count} attached)"
                        ),
                        suggestion: "Keep at most 10 reference inputs; extra references beyond 10 will be ignored.".to_owned(),
                    });
                }
            }
            ModelAdapter::Flux2KleinKv => {
                // Full BF16: 4B ~10–12 GB, 9B ~29 GB (transformer ~18 GB, Qwen3 ~16 GB).
                let is_4b = lower_model.contains("4b");
                let no_offload_min_gb = if is_mlx_effective {
                    if is_4b { 5.0 } else { 11.0 }
                } else if is_4b {
                    12.0
                } else {
                    30.0
                };
                if hw.backend != GpuBackend::CpuOnly && !is_mlx_effective {
                    if system.offload_mode == OffloadMode::None && vram_gb < no_offload_min_gb {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.2-klein{} without offload needs ~{:.0} GB VRAM (detected {:.0} GB)",
                                if is_4b { "-4B" } else { "" },
                                no_offload_min_gb,
                                vram_gb
                            ),
                            suggestion: if hw.backend == GpuBackend::Mps {
                                "Enable Staged Unload or switch Device to MLX (4-bit/8-bit) in System Config.".to_owned()
                            } else {
                                "Set Offload Mode to Sequential CPU, Group Leaf, or Model CPU in System Config.".to_owned()
                            },
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu
                        && !is_4b
                        && vram_gb < 19.0
                        && !lower_model.contains("fp8")
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.2-klein BF16 Model CPU Offload can exceed {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "On 12–16 GB GPUs, use Sequential CPU / Group Leaf offload or FLUX.2-klein-4B.".to_owned(),
                        });
                    }
                    if lower_model.contains("fp8") && !hw.supports_fp8 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: "FP8 checkpoint selected on GPU without native FP8 tensor cores".to_owned(),
                            suggestion: "Ampere (RTX 30xx) and older GPUs lack native FP8; prefer BF16 with offload or FLUX.2-klein-4B.".to_owned(),
                        });
                    }
                } else if hw.backend == GpuBackend::Mps
                    && is_mlx_effective
                    && system.offload_mode == OffloadMode::None
                    && vram_gb < no_offload_min_gb
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "FLUX.2-klein MLX may exceed {:.0} GB unified memory without Staged Unload",
                            vram_gb
                        ),
                        suggestion: "Enable Staged Unload or use 4-bit MLX quantization in System Config.".to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "FLUX.2-klein requires width and height divisible by 16 (e.g. 1024x1024, 1344x768).".to_owned(),
                    });
                }
                if item.tuning.steps > 16 && !lower_model.contains("base") {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "FLUX.2-klein is step-distilled for 4–8 steps (currently {})",
                            item.tuning.steps
                        ),
                        suggestion: "High step counts (20+) slow generation and can degrade distilled FLUX.2-klein outputs.".to_owned(),
                    });
                }
            }
            ModelAdapter::Ideogram46 => {
                // Full BF16 ~38 GB; DiT ~18.6 GB, Qwen3-VL ~16 GB.
                if hw.backend != GpuBackend::CpuOnly {
                    if system.offload_mode == OffloadMode::None && vram_gb < 42.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "Ideogram 4.6 without offload needs ~38–44 GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: "Use Group Leaf offload (BF16 with 48+ GB RAM) or 4-bit NF4 + Model CPU Offload.".to_owned(),
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu
                        && !is_nf4
                        && vram_gb < 20.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "Ideogram 4.6 BF16 + Model CPU Offload OOMs on {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Switch Offload Mode to Group Leaf (with use_stream=false) or set Quantization to 4-bit NF4.".to_owned(),
                        });
                    }
                    if system.offload_mode == OffloadMode::GroupLeaf
                        && system.group_offload_use_stream
                        && vram_gb <= 13.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: "Group offload CUDA stream enabled on 12 GB VRAM".to_owned(),
                            suggestion: "Set `group_offload_use_stream: false` in System Config (Advanced) to prevent VRAM ceiling spikes on 12 GB GPUs.".to_owned(),
                        });
                    }
                    if !is_nf4 && ram_gb > 0.0 && ram_gb < 44.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "Ideogram 4.6 BF16 needs ~38 GB host RAM when offloading (detected {:.0} GB)",
                                ram_gb
                            ),
                            suggestion: "Enable 4-bit NF4 quantization in System Config to cut RAM usage dramatically.".to_owned(),
                        });
                    }
                }
                if !item.tuning.width.is_multiple_of(32) || !item.tuning.height.is_multiple_of(32) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 32",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "Ideogram 4.6 requires width and height divisible by 32 (e.g. 1024x1024, 1344x768).".to_owned(),
                    });
                }
                let min_side = item.tuning.width.min(item.tuning.height);
                let max_side = item.tuning.width.max(item.tuning.height);
                if min_side < 256
                    || max_side > 8192
                    || pixels > 4096 * 4096
                    || (min_side > 0 && (max_side as u64) > (min_side as u64) * 6)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope: scope.clone(),
                        title: format!(
                            "Ideogram 4.6 resolution {}x{} exceeds pipeline limits",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "Ideogram 4.6 requires sides 256–8192 px, aspect ratio <= 6:1, and total area <= 4096x4096 (16.8 MP).".to_owned(),
                    });
                }
            }
            ModelAdapter::QwenImageEdit => {
                // Q4_K_M ~12.8 GB + Qwen2.5-VL ~16.6 GB; full BF16 ~58 GB.
                if hw.backend != GpuBackend::CpuOnly && !is_mlx_effective {
                    if system.offload_mode == OffloadMode::None
                        && ((is_gguf && vram_gb < 30.0) || (!is_gguf && vram_gb < 60.0))
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "Qwen-Image-Edit without offload will OOM on {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Enable Sequential CPU (12 GB) or Model CPU Offload (16–24 GB) in System Config.".to_owned(),
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu && vram_gb < 15.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "Qwen-Image-Edit Model CPU Offload is tight on {:.0} GB VRAM (Qwen2.5-VL is ~16 GB)",
                                vram_gb
                            ),
                            suggestion: "Switch Offload Mode to Sequential CPU or Group Leaf in System Config for reliable 12 GB execution.".to_owned(),
                        });
                    }
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "Qwen-Image-Edit requires width and height divisible by 16 (e.g. 1024x1024).".to_owned(),
                    });
                }
            }
            ModelAdapter::Wan22 => {
                let is_14b = lower_model.contains("14b") || lower_model.contains("a14b");
                let grid = if lower_model.contains("5b") { 32 } else { 16 };
                if hw.backend != GpuBackend::CpuOnly {
                    if system.offload_mode == OffloadMode::None
                        && ((is_14b && vram_gb < 44.0) || (!is_14b && vram_gb < 22.0))
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "Wan video without offload exceeds {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Set Offload Mode to Sequential CPU or Group Leaf (12–16 GB) or Model CPU (24 GB).".to_owned(),
                        });
                    } else if is_14b
                        && system.offload_mode == OffloadMode::ModelCpu
                        && !is_gguf
                        && vram_gb < 22.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "Wan 14B/A14B BF16 + Model CPU Offload will OOM on {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Use Sequential CPU / Group Leaf offload or select a GGUF variant for 12–16 GB GPUs.".to_owned(),
                        });
                    }
                    if is_14b && ram_gb > 0.0 && ram_gb < 40.0 && !is_gguf {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "Wan 2.2 A14B MoE offloading uses ~35–50 GB RAM (detected {:.0} GB)",
                                ram_gb
                            ),
                            suggestion: "Consider Wan2.2-TI2V-5B or a GGUF quantized variant to avoid heavy disk swap.".to_owned(),
                        });
                    }
                }
                if let Some(frames) = item.tuning.num_frames
                    && (frames < 5 || (frames - 1) % 4 != 0)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!("Frame count {frames} does not match Wan's 4n+1 rule"),
                        suggestion: "Use a 4n+1 frame count such as 49, 81, or 121 to prevent temporal artifacts or pipeline errors.".to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(grid)
                    || !item.tuning.height.is_multiple_of(grid)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Video size {}x{} is not divisible by {grid}",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: format!(
                            "Adjust width and height to multiples of {grid} (e.g. 704x1280 for TI2V-5B or 480x832 for 14B)."
                        ),
                    });
                }
                if vram_gb <= 16.0 && (!system.vae_tiling || !system.vae_slicing) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "VAE Tiling / Slicing disabled for video on <=16 GB VRAM".to_owned(),
                        suggestion: "Enable both VAE Tiling and VAE Slicing in System Config to prevent OOM during final video decode.".to_owned(),
                    });
                }
                let has_first = step.resolved_inputs.iter().any(|inp| {
                    matches!(
                        inp.role,
                        crate::project::InputRole::FirstFrame
                            | crate::project::InputRole::Reference
                    )
                });
                let has_last = step
                    .resolved_inputs
                    .iter()
                    .any(|inp| inp.role == crate::project::InputRole::LastFrame);
                if has_last && !has_first {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope: scope.clone(),
                        title: "Wan 2.2 Last Frame requires a First Frame input".to_owned(),
                        suggestion: "Attach a First Frame (or Reference) image alongside Last Frame, or change this input's role to First Frame.".to_owned(),
                    });
                } else if has_last && (lower_model.contains("ti2v") || lower_model.contains("5b")) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "Wan 2.2 TI2V-5B ignores Last Frame in diffusers".to_owned(),
                        suggestion: "Wan2.2-TI2V-5B uses `expand_timesteps` (first-frame only). Use Wan2.2-I2V-A14B (Diffusers or GGUF) or MiniMax-H3 for First -> Last Frame bridging.".to_owned(),
                    });
                }
            }
            ModelAdapter::Flux2Dev => {
                // 32B DiT (~64 GB) + Mistral-3-24B (~48 GB) + VAE: ~112 GB BF16 total (~70 GB peak
                // when Mistral-3 is precomputed & unloaded first), ~24 GB in 4-bit BnB.
                let pre_4bit = lower_model.contains("4bit") || lower_model.contains("bnb");
                let staged_te = system.precompute_and_unload_text_encoder;
                let none_need = if pre_4bit || is_nf4 {
                    24.0
                } else if staged_te {
                    72.0
                } else {
                    118.0
                };
                if hw.backend != GpuBackend::CpuOnly {
                    if system.offload_mode == OffloadMode::None && vram_gb < none_need {
                        let suggestion = if hw.backend == GpuBackend::Mps {
                            "Switch Offload Mode to Staged Unload (Unified Memory) and keep Precompute & Unload Text Encoder enabled (~70 GB peak vs ~112 GB simultaneous).".to_owned()
                        } else {
                            "Enable Precompute & Unload Text Encoder + Model CPU / Group Leaf offload, or use 4-bit NF4 / diffusers/FLUX.2-dev-bnb-4bit.".to_owned()
                        };
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.2-dev without offload needs ~{none_need:.0} GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion,
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu
                        && !is_nf4
                        && !pre_4bit
                        && vram_gb < 68.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.2-dev BF16 + Model CPU Offload exceeds {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Enable 4-bit NF4 quantization or switch to Group Leaf / Sequential CPU offload.".to_owned(),
                        });
                    }
                    if !is_nf4 && !pre_4bit && ram_gb > 0.0 && ram_gb < 72.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.2-dev BF16 needs ~72+ GB RAM even with staged text encoder (detected {:.0} GB)",
                                ram_gb
                            ),
                            suggestion: if hw.backend == GpuBackend::Mps {
                                "Ensure Precompute & Unload Text Encoder and Staged Unload are enabled, or use FLUX.2-klein-9B (8-bit MLX) on lower-RAM Macs.".to_owned()
                            } else {
                                "Use 4-bit NF4 quantization or `diffusers/FLUX.2-dev-bnb-4bit` to dramatically lower memory usage.".to_owned()
                            },
                        });
                    }
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "FLUX.2-dev requires width and height divisible by 16 (e.g. 1024x1024, 1280x720).".to_owned(),
                    });
                }
            }
            ModelAdapter::Flux1 => {
                // 12B DiT + T5-XXL + CLIP-L: ~32 GB BF16 full GPU; ~10-12 GB NF4 + ModelCpu.
                if hw.backend != GpuBackend::CpuOnly && !is_mlx_effective {
                    if system.offload_mode == OffloadMode::None && vram_gb < 32.0 && !is_nf4 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.1 without offload needs ~32 GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: "Set Offload Mode to Model CPU (24 GB), Sequential CPU / Group Leaf, or enable 4-bit NF4.".to_owned(),
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu
                        && vram_gb < 22.0
                        && !is_nf4
                        && !is_gguf
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "FLUX.1 BF16 + Model CPU Offload can exceed {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "On 12–16 GB GPUs, use Sequential CPU / Group Leaf offload or enable 4-bit NF4 quantization.".to_owned(),
                        });
                    }
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "FLUX.1 requires width and height divisible by 16.".to_owned(),
                    });
                }
            }
            ModelAdapter::QwenImage => {
                let is_21 = lower_model.contains("2.1") || lower_model.contains("2_1");
                if hw.backend != GpuBackend::CpuOnly && !is_mlx_effective {
                    let full_need = if is_21 {
                        24.0
                    } else if is_gguf {
                        30.0
                    } else {
                        56.0
                    };
                    if system.offload_mode == OffloadMode::None && vram_gb < full_need && !is_nf4 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "Qwen-Image without offload needs ~{full_need:.0} GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: "Enable Model CPU (16–24 GB) or Sequential CPU / Group Leaf offload (12 GB) in System Config.".to_owned(),
                        });
                    } else if !is_21
                        && system.offload_mode == OffloadMode::ModelCpu
                        && vram_gb < 16.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "Qwen-Image 20B + Model CPU Offload is tight on {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Use Sequential CPU / Group Leaf offload or Qwen-Image-2.1 (7B) on 12 GB GPUs.".to_owned(),
                        });
                    }
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "Qwen-Image requires width and height divisible by 16."
                            .to_owned(),
                    });
                }
            }
            ModelAdapter::ZImage => {
                // 6B DiT + Qwen3-4B: ~18 GB full BF16; ~10-12 GB with ModelCpu.
                if hw.backend != GpuBackend::CpuOnly
                    && !is_mlx_effective
                    && system.offload_mode == OffloadMode::None
                    && vram_gb < 20.0
                    && !is_nf4
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Z-Image without offload may exceed {:.0} GB VRAM (~18–20 GB BF16)",
                            vram_gb
                        ),
                        suggestion: "Use Model CPU or Group Leaf offload in System Config for 12–16 GB GPUs.".to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "Z-Image requires width and height divisible by 16.".to_owned(),
                    });
                }
            }
            ModelAdapter::Sdxl => {
                // ~7-8 GB full GPU.
                if hw.backend != GpuBackend::CpuOnly
                    && system.offload_mode == OffloadMode::None
                    && vram_gb < 8.0
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "SDXL without offload may exceed {:.0} GB VRAM",
                            vram_gb
                        ),
                        suggestion: "Enable Model CPU Offload and VAE Tiling in System Config on <=8 GB GPUs.".to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(8) || !item.tuning.height.is_multiple_of(8) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 8",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion:
                            "SDXL requires width and height divisible by 8 (16 recommended)."
                                .to_owned(),
                    });
                }
            }
            ModelAdapter::Sd15 => {
                if !item.tuning.width.is_multiple_of(8) || !item.tuning.height.is_multiple_of(8) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 8",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "SD 1.5 requires width and height divisible by 8 (512x512–768x768 recommended).".to_owned(),
                    });
                }
            }
            ModelAdapter::Sd35 => {
                let is_large = lower_model.contains("large");
                let full_need = if is_large { 26.0 } else { 15.0 };
                if hw.backend != GpuBackend::CpuOnly {
                    if system.offload_mode == OffloadMode::None && vram_gb < full_need && !is_nf4 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "SD 3.5 without offload needs ~{full_need:.0} GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: "Enable Model CPU, Group Leaf, Sequential CPU offload, or 4-bit NF4 in System Config.".to_owned(),
                        });
                    } else if is_large
                        && system.offload_mode == OffloadMode::ModelCpu
                        && !is_nf4
                        && vram_gb < 18.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "SD 3.5 Large BF16 + Model CPU Offload is tight on {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Use Group Leaf / Sequential CPU offload or 4-bit NF4 on 12–16 GB GPUs.".to_owned(),
                        });
                    }
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "SD 3.5 requires width and height divisible by 16.".to_owned(),
                    });
                }
            }
            ModelAdapter::HiDreamI1 => {
                // 17B DiT + Llama-3.1-8B + T5-XXL + CLIP: ~48 GB full BF16.
                if hw.backend != GpuBackend::CpuOnly {
                    if system.offload_mode == OffloadMode::None && vram_gb < 48.0 && !is_nf4 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "HiDream-I1 without offload needs ~48 GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: "Enable Sequential CPU / Group Leaf offload or 4-bit NF4 quantization.".to_owned(),
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu
                        && !is_nf4
                        && vram_gb < 28.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "HiDream-I1 BF16 + Model CPU Offload exceeds {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion:
                                "Switch to Sequential CPU / Group Leaf offload or enable 4-bit NF4."
                                    .to_owned(),
                        });
                    }
                    if !is_nf4 && ram_gb > 0.0 && ram_gb < 44.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "HiDream-I1 BF16 offloading uses ~44+ GB host RAM (detected {:.0} GB)",
                                ram_gb
                            ),
                            suggestion: "Enable 4-bit NF4 quantization in System Config to reduce RAM requirements.".to_owned(),
                        });
                    }
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Resolution {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "HiDream-I1 requires width and height divisible by 16."
                            .to_owned(),
                    });
                }
            }
            ModelAdapter::MiniMaxH3 => {
                // Partitioned 61.7 GB BF16 transformer + Qwen3-VL + Video/Audio VAEs.
                if hw.backend != GpuBackend::CpuOnly {
                    if system.offload_mode == OffloadMode::None && vram_gb < 80.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "MiniMax-H3 (~62 GB transformer partition) without offload exceeds {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Enable Model CPU / Sequential CPU / Group Leaf offload so MiniMax-H3 uses ComponentsManager auto CPU offload.".to_owned(),
                        });
                    } else if vram_gb < 24.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "MiniMax-H3 is very VRAM-intensive on {:.0} GB GPUs (24 GB+ VRAM & 64 GB+ RAM recommended)",
                                vram_gb
                            ),
                            suggestion: "Keep CPU offload enabled and start with Small/Medium 32 px resolution and 124 frames (~5s).".to_owned(),
                        });
                    }
                    if ram_gb > 0.0 && ram_gb < 64.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "MiniMax-H3 offloading needs ~64+ GB host RAM (detected {:.0} GB)",
                                ram_gb
                            ),
                            suggestion: "Close memory-heavy apps or expect heavy swap when offloading the 61.7 GB partition.".to_owned(),
                        });
                    }
                }
                if let Some(frames) = item.tuning.num_frames
                    && (!(124..=362).contains(&frames) || (frames - 5) % 17 != 0)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Frame count {frames} does not match MiniMax-H3's 17n+5 rule (124–362 frames)"
                        ),
                        suggestion: "Use 124 (~5s), 175 (~7.3s), 243 (~10s), or 362 (~15s) frames at 24 fps.".to_owned(),
                    });
                }
                if let Some(fps) = item.tuning.fps
                    && fps != 24
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "MiniMax-H3 uses a fixed 24 fps framerate (configured {fps} fps)"
                        ),
                        suggestion: "Set FPS to 24 for accurate MiniMax-H3 timing and audio sync."
                            .to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(32) || !item.tuning.height.is_multiple_of(32) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Video size {}x{} is not divisible by 32",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "MiniMax-H3 requires width and height divisible by 32 (e.g. 1344x768, 1024x576, 768x768).".to_owned(),
                    });
                }
            }
            ModelAdapter::LtxVideo => {
                let is_ltx2 = crate::models::is_ltx2_repo(&lower_model);
                let full_need = if is_ltx2 { 32.0 } else { 12.0 };
                if hw.backend != GpuBackend::CpuOnly && !is_mlx_effective {
                    if system.offload_mode == OffloadMode::None && vram_gb < full_need && !is_nf4 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "LTX video without offload needs ~{full_need:.0} GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: "Set Offload Mode to Sequential CPU, Group Leaf, or Model CPU in System Config.".to_owned(),
                        });
                    } else if is_ltx2
                        && system.offload_mode == OffloadMode::ModelCpu
                        && !is_nf4
                        && vram_gb < 20.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "LTX-2 BF16 + Model CPU Offload can exceed {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion:
                                "Use Sequential CPU or Group Leaf offload on 12–16 GB GPUs."
                                    .to_owned(),
                        });
                    }
                }
                if let Some(frames) = item.tuning.num_frames
                    && (frames < 9 || (frames - 1) % 8 != 0)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!("Frame count {frames} does not match LTX's 8n+1 rule"),
                        suggestion: "Use an 8n+1 frame count such as 49, 81, 97, 121, or 161."
                            .to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(32) || !item.tuning.height.is_multiple_of(32) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Video size {}x{} is not divisible by 32",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "LTX requires width and height divisible by 32 (e.g. 768x512, 832x480, 1280x704).".to_owned(),
                    });
                }
                if vram_gb <= 16.0 && (!system.vae_tiling || !system.vae_slicing) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "VAE Tiling / Slicing disabled for LTX video on <=16 GB VRAM".to_owned(),
                        suggestion: "Enable both VAE Tiling and VAE Slicing in System Config to prevent decode OOM.".to_owned(),
                    });
                }
            }
            ModelAdapter::HunyuanVideo => {
                let is_v15 = lower_model.contains("1.5") || lower_model.contains("1_5");
                let full_need = if is_v15 { 26.0 } else { 36.0 };
                if hw.backend != GpuBackend::CpuOnly {
                    if system.offload_mode == OffloadMode::None && vram_gb < full_need && !is_nf4 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Critical,
                            scope: scope.clone(),
                            title: format!(
                                "HunyuanVideo without offload needs ~{full_need:.0} GB VRAM (detected {:.0} GB)",
                                vram_gb
                            ),
                            suggestion: "Enable Sequential CPU / Group Leaf offload (12–16 GB) or Model CPU (24 GB) in System Config.".to_owned(),
                        });
                    } else if system.offload_mode == OffloadMode::ModelCpu
                        && !is_nf4
                        && vram_gb < 18.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "HunyuanVideo BF16 + Model CPU Offload can exceed {:.0} GB VRAM",
                                vram_gb
                            ),
                            suggestion: "Use Sequential CPU / Group Leaf offload or 4-bit NF4 on 12–16 GB GPUs.".to_owned(),
                        });
                    }
                }
                if let Some(frames) = item.tuning.num_frames
                    && (frames < 5 || (frames - 1) % 4 != 0)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Frame count {frames} does not match HunyuanVideo's 4n+1 rule"
                        ),
                        suggestion: "Use a 4n+1 frame count such as 49, 61, 81, or 121.".to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Video size {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion: "HunyuanVideo requires width and height divisible by 16 (e.g. 848x480, 1280x720).".to_owned(),
                    });
                }
                if vram_gb <= 16.0 && (!system.vae_tiling || !system.vae_slicing) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "VAE Tiling / Slicing disabled for HunyuanVideo on <=16 GB VRAM"
                            .to_owned(),
                        suggestion: "Enable both VAE Tiling and VAE Slicing in System Config."
                            .to_owned(),
                    });
                }
            }
            ModelAdapter::CogVideoX => {
                let is_2b = lower_model.contains("2b");
                let full_need = if is_2b { 12.0 } else { 22.0 };
                if hw.backend != GpuBackend::CpuOnly
                    && system.offload_mode == OffloadMode::None
                    && vram_gb < full_need
                    && !is_nf4
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Critical,
                        scope: scope.clone(),
                        title: format!(
                            "CogVideoX without offload needs ~{full_need:.0} GB VRAM (detected {:.0} GB)",
                            vram_gb
                        ),
                        suggestion: "Enable Sequential CPU or Model CPU Offload and VAE Tiling in System Config.".to_owned(),
                    });
                }
                if let Some(frames) = item.tuning.num_frames
                    && (frames < 5 || (frames - 1) % 4 != 0)
                {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!("Frame count {frames} does not match CogVideoX's 4n+1 rule"),
                        suggestion: "Use a 4n+1 frame count such as 25, 49, or 81.".to_owned(),
                    });
                }
                if !item.tuning.width.is_multiple_of(16) || !item.tuning.height.is_multiple_of(16) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Video size {}x{} is not divisible by 16",
                            item.tuning.width, item.tuning.height
                        ),
                        suggestion:
                            "CogVideoX requires width and height divisible by 16 (e.g. 720x480)."
                                .to_owned(),
                    });
                }
                if vram_gb <= 16.0 && (!system.vae_tiling || !system.vae_slicing) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: "VAE Tiling / Slicing disabled for CogVideoX on <=16 GB VRAM"
                            .to_owned(),
                        suggestion: "Enable both VAE Tiling and VAE Slicing in System Config."
                            .to_owned(),
                    });
                }
            }
            ModelAdapter::VideoPostProcess => {
                let pp = &item.tuning.post_process;
                if pp.needs_diffusion_vsr() {
                    if !(hw.backend == GpuBackend::Mps
                        && pp.upscale.engine == crate::project::UpscaleEngine::SeedVr2)
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "{} is experimental and requires a Diffusers-compatible checkpoint repo",
                                pp.upscale.engine.short_label()
                            ),
                            suggestion: "Upstream SeedVR2 / FlashVSR repos use custom non-Diffusers scripts and will fail unless pointed at a mainline Diffusers-format repo (model_index.json). For reliable out-of-the-box upscaling, select SPAN ClearReality, 4x-UltraSharp, or Real-ESRGAN AnimeVideo v3.".to_owned(),
                        });
                    }
                    let min_vram = match pp.upscale.engine {
                        crate::project::UpscaleEngine::SeedVr2 => 12.0,
                        _ => 8.0,
                    };
                    if hw.backend != GpuBackend::CpuOnly && vram_gb > 0.0 && vram_gb < min_vram {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "{} Diffusion VSR recommends >= {:.0} GB VRAM (detected {:.1} GB)",
                                pp.upscale.engine.short_label(),
                                min_vram,
                                vram_gb
                            ),
                            suggestion: "Enable CPU Offload in System Config, lower Temporal Chunk Frames to 9–13, or switch to fast SPAN / Real-ESRGAN upscaling.".to_owned(),
                        });
                    }
                    let chunk = pp.upscale.diffusion_chunk_frames;
                    if chunk < 5 || (chunk - 1) % 4 != 0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "Diffusion VSR chunk size ({chunk}) is not 4n+1 aligned"
                            ),
                            suggestion: "Use a 4n+1 chunk size (e.g. 9, 13, 17, 21, 33) for smooth temporal VAE blending.".to_owned(),
                        });
                    }
                }
                if pp.needs_tiling_hint(vram_gb) {
                    warnings.push(PreflightWarning {
                        severity: WarningSeverity::Warning,
                        scope: scope.clone(),
                        title: format!(
                            "Untiled high-res neural upscaling on {:.1} GB VRAM may OOM",
                            vram_gb
                        ),
                        suggestion: "Set Tile Size to Auto (or 512 px) in Post-Process Tuning -> Spatial Upscaling for seamless tiled inference.".to_owned(),
                    });
                }
            }
            ModelAdapter::Story => {}
            ModelAdapter::LoraTrain => {
                let lt = &item.tuning.lora_train;
                if hw.backend != GpuBackend::CpuOnly && vram_gb > 0.0 {
                    let target_arch = crate::models::lora_train_target_adapter(&item.model_id);
                    let family = crate::models::lora_train_family_label(&item.model_id);
                    let est_min_gb: f32 = match target_arch {
                        Some(ModelAdapter::Sdxl) => 8.0,
                        Some(ModelAdapter::ZImage) => {
                            if is_nf4 {
                                8.0
                            } else {
                                15.0
                            }
                        }
                        Some(ModelAdapter::Flux1) => {
                            if is_nf4 {
                                12.0
                            } else {
                                24.0
                            }
                        }
                        Some(ModelAdapter::QwenImage) => {
                            if is_nf4 {
                                16.0
                            } else {
                                32.0
                            }
                        }
                        _ => {
                            let is_4b = lower_model.contains("4b");
                            match (is_4b, is_nf4) {
                                (true, true) => 7.0,
                                (true, false) => 11.0,
                                (false, true) => 11.0,
                                (false, false) => 20.0,
                            }
                        }
                    };
                    if vram_gb < est_min_gb {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: format!(
                                "{family} LoRA training on {:.1} GB VRAM may be tight (est. ~{:.0} GB)",
                                vram_gb, est_min_gb
                            ),
                            suggestion: if !is_nf4 && hw.backend == GpuBackend::Cuda && target_arch != Some(ModelAdapter::Sdxl) {
                                "Enable 4-bit NF4 Quantization in System Config (QLoRA), keep Gradient Checkpointing on, and use 512–768 px resolution with Attention Only targets.".to_owned()
                            } else {
                                "Keep Gradient Checkpointing enabled, use 512–768 px resolution, batch size 1, and Attention Only target layers to minimize memory usage.".to_owned()
                            },
                        });
                    }
                    if !lt.gradient_checkpointing && vram_gb < 36.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: scope.clone(),
                            title: "Gradient Checkpointing is disabled for LoRA training".to_owned(),
                            suggestion: "Enable Gradient Checkpointing in LoRA Training settings to cut activation VRAM dramatically with minimal speed impact.".to_owned(),
                        });
                    }
                }
            }
            ModelAdapter::VideoConcat
            | ModelAdapter::Mock
            | ModelAdapter::StableAudio
            | ModelAdapter::AudioLdm2
            | ModelAdapter::MusicGen
            | ModelAdapter::MmAudio
            | ModelAdapter::HunyuanFoley
            | ModelAdapter::TangoFlux
            | ModelAdapter::Bark
            | ModelAdapter::MlxAudio => {}
        }

        let is_spatial_image = !matches!(
            item.adapter,
            ModelAdapter::Wan22
                | ModelAdapter::MiniMaxH3
                | ModelAdapter::LtxVideo
                | ModelAdapter::HunyuanVideo
                | ModelAdapter::CogVideoX
                | ModelAdapter::VideoConcat
                | ModelAdapter::VideoPostProcess
                | ModelAdapter::LoraTrain
                | ModelAdapter::Story
                | ModelAdapter::Mock
                | ModelAdapter::StableAudio
                | ModelAdapter::AudioLdm2
                | ModelAdapter::MusicGen
                | ModelAdapter::MmAudio
                | ModelAdapter::HunyuanFoley
                | ModelAdapter::TangoFlux
                | ModelAdapter::Bark
                | ModelAdapter::MlxAudio
        );
        if is_spatial_image
            && vram_gb > 0.0
            && ((vram_gb <= 16.0 && pixels > 1_600_000) || pixels > 3_500_000)
            && (!system.vae_tiling || !system.vae_slicing)
        {
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Warning,
                scope: scope.clone(),
                title: format!(
                    "High resolution ({}x{}) with VAE Tiling/Slicing disabled",
                    item.tuning.width, item.tuning.height
                ),
                suggestion:
                    "Enable VAE Tiling and VAE Slicing in System Config to avoid decode OOM spikes."
                        .to_owned(),
            });
        }
        if is_spatial_image && vram_gb > 0.0 && vram_gb <= 24.0 && pixels > 4_200_000 {
            let mp = (pixels as f64) / 1_000_000.0;
            warnings.push(PreflightWarning {
                severity: WarningSeverity::Warning,
                scope: scope.clone(),
                title: format!(
                    "Ultra-high resolution ({}x{}, {mp:.1} MP) is very heavy on {:.0} GB VRAM",
                    item.tuning.width, item.tuning.height, vram_gb
                ),
                suggestion:
                    "Keep VAE Tiling/Slicing and CPU offload enabled, or use XL (2K) and upscale if attention/VAE runs out of memory."
                        .to_owned(),
            });
        }

        // Evaluate embedded post-video Audio generation compatibility on VideoGenerate items.
        if item.kind == crate::project::WorkItemKind::VideoGenerate && item.audio.enabled {
            let audio_adapter = item.audio.effective_adapter();
            let audio_scope = format!("{} · Audio", item.name);
            let audio_lower = item.audio.model_id.to_ascii_lowercase();
            if hw.backend != GpuBackend::Mps
                && (crate::models::is_mlx_repo_id(&item.audio.model_id)
                    || audio_adapter == ModelAdapter::MlxAudio)
            {
                warnings.push(PreflightWarning {
                    severity: WarningSeverity::Critical,
                    scope: audio_scope.clone(),
                    title: format!(
                        "Audio model `{}` requires Apple Silicon MLX",
                        item.audio.model_id
                    ),
                    suggestion: "Pick a cross-platform audio model (AudioLDM 2, Stable Audio, MusicGen, MMAudio, Bark) for this GPU."
                        .to_owned(),
                });
            }
            match audio_adapter {
                ModelAdapter::MiniMaxH3 => {
                    if hw.backend != GpuBackend::CpuOnly {
                        if system.offload_mode == OffloadMode::None && vram_gb < 80.0 {
                            warnings.push(PreflightWarning {
                                severity: WarningSeverity::Critical,
                                scope: audio_scope.clone(),
                                title: format!(
                                    "MiniMax-H3 audio extraction (ref2va, ~62 GB) without offload exceeds {vram_gb:.0} GB VRAM"
                                ),
                                suggestion: "Enable CPU offload in System Config or pick a lighter dedicated audio model (AudioLDM 2, Stable Audio, MMAudio).".to_owned(),
                            });
                        } else if vram_gb < 24.0 {
                            warnings.push(PreflightWarning {
                                severity: WarningSeverity::Warning,
                                scope: audio_scope,
                                title: format!(
                                    "MiniMax-H3 audio mode runs the full 61.7 GB ref2va joint pass on {vram_gb:.0} GB VRAM"
                                ),
                                suggestion: "Keep CPU offload enabled, or use MMAudio / Stable Audio / AudioLDM 2 for much faster low-VRAM audio generation.".to_owned(),
                            });
                        }
                    }
                }
                ModelAdapter::LtxVideo => {
                    if hw.backend != GpuBackend::CpuOnly
                        && system.offload_mode == OffloadMode::None
                        && vram_gb < 32.0
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: audio_scope,
                            title: format!(
                                "LTX-2 audio extraction without offload may exceed {vram_gb:.0} GB VRAM"
                            ),
                            suggestion: "Enable CPU offload in System Config or use a dedicated audio model.".to_owned(),
                        });
                    }
                }
                ModelAdapter::HunyuanFoley => {
                    if vram_gb > 0.0 && vram_gb < 12.0 && system.offload_mode == OffloadMode::None {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: audio_scope,
                            title: format!(
                                "HunyuanVideo-Foley (~10–12 GB) with Offload=None on {vram_gb:.1} GB VRAM"
                            ),
                            suggestion: "Enable Model CPU Offload or Sequential CPU Offload in System Config.".to_owned(),
                        });
                    }
                }
                ModelAdapter::MusicGen => {
                    let is_large = audio_lower.contains("large");
                    if is_large && vram_gb > 0.0 && vram_gb < 8.0 {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: audio_scope,
                            title: format!(
                                "MusicGen Large (~7–9 GB) may be tight on {vram_gb:.1} GB VRAM"
                            ),
                            suggestion: "Use `facebook/musicgen-stereo-medium` or `facebook/musicgen-small` for <8 GB GPUs.".to_owned(),
                        });
                    }
                }
                ModelAdapter::StableAudio => {
                    if !audio_lower.contains("small")
                        && vram_gb > 0.0
                        && vram_gb < 6.0
                        && system.offload_mode == OffloadMode::None
                    {
                        warnings.push(PreflightWarning {
                            severity: WarningSeverity::Warning,
                            scope: audio_scope,
                            title: format!(
                                "Stable Audio Open 1.0 (~6 GB) with Offload=None on {vram_gb:.1} GB VRAM"
                            ),
                            suggestion: "Enable Model CPU Offload or try `stabilityai/stable-audio-open-small`.".to_owned(),
                        });
                    }
                }
                ModelAdapter::AudioLdm2
                | ModelAdapter::MmAudio
                | ModelAdapter::TangoFlux
                | ModelAdapter::Bark
                | ModelAdapter::MlxAudio
                | ModelAdapter::Mock => {}
                _ => {}
            }
        }
    }

    warnings
}

/// Automatically adjusts fixable project/work-item settings flagged by
/// `evaluate_queue_compatibility` (such as precision, offload mode, VAE tiling/slicing,
/// resolution grid alignment, and Wan 2.2 `4n+1` frame counts), returning human-readable
/// descriptions of every change applied (#30).
pub fn auto_adjust_project_for_preflight(
    hw: &HardwareProfile,
    project: &mut crate::project::Project,
    target_ids: &[String],
) -> Vec<String> {
    let targets: std::collections::HashSet<&str> = target_ids.iter().map(String::as_str).collect();
    let mut selected: Vec<&mut crate::project::WorkItem> = project
        .work_items
        .iter_mut()
        .filter(|w| targets.is_empty() || targets.contains(w.id.as_str()))
        .collect();
    auto_adjust_system_and_items(hw, &mut project.system, &mut selected)
}

/// Automatically adjusts fixable `SystemConfig` and immutable `QueuedWorkItem` snapshot settings
/// flagged by `evaluate_queue_compatibility`, without mutating live project work items.
pub fn auto_adjust_queued_items_for_preflight(
    hw: &HardwareProfile,
    system: &mut SystemConfig,
    queued_items: &mut [crate::project::QueuedWorkItem],
) -> Vec<String> {
    let mut refs: Vec<&mut crate::project::WorkItem> = Vec::new();
    for q in queued_items.iter_mut() {
        refs.push(&mut q.item);
        for up in q.upstream_snapshots.iter_mut() {
            refs.push(up);
        }
    }
    auto_adjust_system_and_items(hw, system, &mut refs)
}

fn auto_adjust_system_and_items(
    hw: &HardwareProfile,
    system: &mut SystemConfig,
    items: &mut [&mut crate::project::WorkItem],
) -> Vec<String> {
    let mut changes = Vec::new();
    let vram_gb = hw.vram_mb as f32 / 1024.0;

    if hw.backend != GpuBackend::CpuOnly && system.dtype == DTypeMode::Bfloat16 && !hw.supports_bf16
    {
        system.dtype = DTypeMode::Float16;
        changes.push("Precision: bfloat16 -> float16".to_owned());
    }
    if matches!(hw.backend, GpuBackend::Mps | GpuBackend::Rocm)
        && system.quantization == QuantizationMode::BnbNf4
    {
        system.quantization = QuantizationMode::None;
        changes
            .push("Quantization: 4-bit NF4 (bitsandbytes) -> None (NVIDIA CUDA-only)".to_owned());
    }
    if hw.backend != GpuBackend::Mps && system.device == crate::project::DeviceMode::Mlx {
        system.device = crate::project::DeviceMode::Auto;
        changes.push("Device: MLX -> Auto (Apple Silicon only)".to_owned());
    }
    if hw.backend != GpuBackend::Mps
        && matches!(
            system.quantization,
            QuantizationMode::Mlx4Bit | QuantizationMode::Mlx8Bit
        )
    {
        system.quantization = QuantizationMode::None;
        changes.push("Quantization: MLX -> None (Apple Silicon only)".to_owned());
    }

    let any_expand = items
        .iter()
        .any(|w| w.expand_prompt || (w.audio.enabled && w.audio.expand_prompt));
    if any_expand && system.local_llm.enabled {
        let llm_lower = system.local_llm.model_id.to_ascii_lowercase();
        let is_large_llm = llm_lower.contains("35b")
            || llm_lower.contains("32b")
            || llm_lower.contains("70b")
            || llm_lower.contains("72b");
        if is_large_llm
            && vram_gb < 20.0
            && !hw.unified_memory
            && system
                .local_llm
                .gpu_layers
                .trim()
                .eq_ignore_ascii_case("all")
        {
            system.local_llm.gpu_layers = "24".to_owned();
            changes.push("Local LLM GPU Layers: all -> 24".to_owned());
        }
    }

    let mut need_offload_upgrade = false;
    let mut need_vae_opts = false;

    for item in items.iter_mut() {
        let item_pixels = (item.tuning.width as u64) * (item.tuning.height as u64);
        if item_pixels > 3_500_000 {
            need_vae_opts = true;
        }
        match item.adapter {
            ModelAdapter::Flux3Klein
            | ModelAdapter::Flux2KleinKv
            | ModelAdapter::Flux1
            | ModelAdapter::QwenImageEdit
            | ModelAdapter::QwenImage
            | ModelAdapter::ZImage
            | ModelAdapter::Sd35 => {
                if hw.backend != GpuBackend::CpuOnly && vram_gb < 24.0 {
                    need_offload_upgrade = true;
                }
                let nw = ((item.tuning.width.max(16) + 8) / 16) * 16;
                let nh = ((item.tuning.height.max(16) + 8) / 16) * 16;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (16px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
            }
            ModelAdapter::Flux2Dev => {
                let lower_m = item.model_id.to_ascii_lowercase();
                let pre_4bit = lower_m.contains("4bit") || lower_m.contains("bnb");
                let is_nf4 = system.quantization == QuantizationMode::BnbNf4;
                if hw.backend != GpuBackend::CpuOnly && !pre_4bit && !is_nf4 {
                    if vram_gb < 118.0 && !system.precompute_and_unload_text_encoder {
                        system.precompute_and_unload_text_encoder = true;
                        changes.push(
                            "Enabled Precompute & Unload Text Encoder for FLUX.2-dev".to_owned(),
                        );
                    }
                    if vram_gb < 72.0
                        || (hw.backend == GpuBackend::Mps
                            && system.offload_mode == OffloadMode::None
                            && vram_gb < 118.0)
                    {
                        need_offload_upgrade = true;
                    }
                }
                let nw = ((item.tuning.width.max(16) + 8) / 16) * 16;
                let nh = ((item.tuning.height.max(16) + 8) / 16) * 16;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (16px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
            }
            ModelAdapter::HiDreamI1 => {
                if hw.backend != GpuBackend::CpuOnly && vram_gb < 48.0 {
                    need_offload_upgrade = true;
                }
                let nw = ((item.tuning.width.max(16) + 8) / 16) * 16;
                let nh = ((item.tuning.height.max(16) + 8) / 16) * 16;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (16px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
            }
            ModelAdapter::Sdxl | ModelAdapter::Sd15 => {
                if hw.backend != GpuBackend::CpuOnly
                    && item.adapter == ModelAdapter::Sdxl
                    && vram_gb < 8.0
                {
                    need_offload_upgrade = true;
                    need_vae_opts = true;
                }
                let nw = ((item.tuning.width.max(16) + 4) / 8) * 8;
                let nh = ((item.tuning.height.max(16) + 4) / 8) * 8;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (8px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
            }
            ModelAdapter::Ideogram46 => {
                if hw.backend != GpuBackend::CpuOnly && vram_gb < 40.0 {
                    need_offload_upgrade = true;
                }
                let nw = ((item.tuning.width.max(32) + 16) / 32) * 32;
                let nh = ((item.tuning.height.max(32) + 16) / 32) * 32;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (32px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
            }
            ModelAdapter::MiniMaxH3 => {
                if hw.backend != GpuBackend::CpuOnly && vram_gb < 80.0 {
                    need_offload_upgrade = true;
                }
                let nw = ((item.tuning.width.max(32) + 16) / 32) * 32;
                let nh = ((item.tuning.height.max(32) + 16) / 32) * 32;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (32px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
                if let Some(frames) = item.tuning.num_frames
                    && (!(124..=362).contains(&frames) || (frames - 5) % 17 != 0)
                {
                    let clamped = frames.clamp(124, 362);
                    let n = (clamped - 5 + 8) / 17;
                    let snapped = (n * 17 + 5).clamp(124, 362);
                    changes.push(format!(
                        "{}: frames {frames} -> {snapped} (17n+5)",
                        item.name
                    ));
                    item.tuning.num_frames = Some(snapped);
                }
                if let Some(fps) = item.tuning.fps
                    && fps != 24
                {
                    changes.push(format!("{}: fps {fps} -> 24 (MiniMax-H3 fixed)", item.name));
                    item.tuning.fps = Some(24);
                }
            }
            ModelAdapter::LtxVideo => {
                if hw.backend != GpuBackend::CpuOnly && vram_gb < 24.0 {
                    need_offload_upgrade = true;
                    need_vae_opts = true;
                }
                let nw = ((item.tuning.width.max(32) + 16) / 32) * 32;
                let nh = ((item.tuning.height.max(32) + 16) / 32) * 32;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (32px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
                if let Some(frames) = item.tuning.num_frames
                    && (frames < 9 || (frames - 1) % 8 != 0)
                {
                    let snapped = (((frames.saturating_sub(1) + 4) / 8) * 8 + 1).max(9);
                    changes.push(format!(
                        "{}: frames {frames} -> {snapped} (8n+1)",
                        item.name
                    ));
                    item.tuning.num_frames = Some(snapped);
                }
            }
            ModelAdapter::HunyuanVideo | ModelAdapter::CogVideoX => {
                if hw.backend != GpuBackend::CpuOnly && vram_gb < 24.0 {
                    need_offload_upgrade = true;
                    need_vae_opts = true;
                }
                let nw = ((item.tuning.width.max(16) + 8) / 16) * 16;
                let nh = ((item.tuning.height.max(16) + 8) / 16) * 16;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} (16px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
                if let Some(frames) = item.tuning.num_frames
                    && (frames < 9 || (frames - 1) % 4 != 0)
                {
                    let snapped = (((frames.saturating_sub(1) + 2) / 4) * 4 + 1).max(9);
                    changes.push(format!(
                        "{}: frames {frames} -> {snapped} (4n+1)",
                        item.name
                    ));
                    item.tuning.num_frames = Some(snapped);
                }
            }
            ModelAdapter::Wan22 => {
                if hw.backend != GpuBackend::CpuOnly && vram_gb < 24.0 {
                    need_offload_upgrade = true;
                    need_vae_opts = true;
                }
                let grid = if item.model_id.to_ascii_lowercase().contains("5b") {
                    32
                } else {
                    16
                };
                let nw = ((item.tuning.width.max(grid) + grid / 2) / grid) * grid;
                let nh = ((item.tuning.height.max(grid) + grid / 2) / grid) * grid;
                if nw != item.tuning.width || nh != item.tuning.height {
                    changes.push(format!(
                        "{}: resolution {}x{} -> {}x{} ({grid}px grid)",
                        item.name, item.tuning.width, item.tuning.height, nw, nh
                    ));
                    item.tuning.width = nw;
                    item.tuning.height = nh;
                }
                if let Some(frames) = item.tuning.num_frames
                    && (frames < 9 || (frames - 1) % 4 != 0)
                {
                    let snapped = (((frames.saturating_sub(1) + 2) / 4) * 4 + 1).max(9);
                    changes.push(format!(
                        "{}: frames {frames} -> {snapped} (4n+1)",
                        item.name
                    ));
                    item.tuning.num_frames = Some(snapped);
                }
            }
            ModelAdapter::VideoPostProcess => {
                let pp = &mut item.tuning.post_process;
                if pp.needs_tiling_hint(vram_gb) {
                    pp.upscale.tile_size = crate::project::TileSizeMode::Auto;
                    changes.push(format!("{}: Tile Size Off -> Auto", item.name));
                }
                if pp.needs_diffusion_vsr() {
                    let chunk = pp.upscale.diffusion_chunk_frames;
                    let snapped = crate::project::snap_diffusion_chunk_frames(chunk);
                    if snapped != chunk {
                        pp.upscale.diffusion_chunk_frames = snapped;
                        changes.push(format!(
                            "{}: Diffusion VSR chunk {chunk} -> {snapped} (4n+1)",
                            item.name
                        ));
                    }
                    if hw.backend != GpuBackend::CpuOnly && vram_gb > 0.0 && vram_gb < 12.0 {
                        need_offload_upgrade = true;
                    }
                }
            }
            ModelAdapter::Story => {}
            ModelAdapter::LoraTrain => {
                let lt = &mut item.tuning.lora_train;
                lt.sanitize();
                if hw.backend != GpuBackend::CpuOnly
                    && vram_gb > 0.0
                    && vram_gb < 32.0
                    && !lt.gradient_checkpointing
                {
                    lt.gradient_checkpointing = true;
                    changes.push(format!("{}: enabled Gradient Checkpointing", item.name));
                }
                if hw.backend != GpuBackend::CpuOnly
                    && vram_gb > 0.0
                    && vram_gb < 18.0
                    && lt.resolution > 768
                {
                    lt.resolution = 768;
                    changes.push(format!("{}: Training Resolution -> 768 px", item.name));
                }
                if hw.backend == GpuBackend::Cuda
                    && vram_gb > 0.0
                    && vram_gb < 20.0
                    && !item.model_id.to_ascii_lowercase().contains("4b")
                    && crate::models::adapter_supports_bnb_nf4(
                        ModelAdapter::LoraTrain,
                        &item.model_id,
                    )
                    && system.quantization == QuantizationMode::None
                {
                    system.quantization = QuantizationMode::BnbNf4;
                    changes.push("Quantization -> 4-bit NF4 (QLoRA)".to_owned());
                }
            }
            ModelAdapter::VideoConcat
            | ModelAdapter::Mock
            | ModelAdapter::StableAudio
            | ModelAdapter::AudioLdm2
            | ModelAdapter::MusicGen
            | ModelAdapter::MmAudio
            | ModelAdapter::HunyuanFoley
            | ModelAdapter::TangoFlux
            | ModelAdapter::Bark
            | ModelAdapter::MlxAudio => {}
        }
    }

    if need_offload_upgrade
        && matches!(
            system.offload_mode,
            OffloadMode::None | OffloadMode::ModelCpu
        )
    {
        if hw.backend == GpuBackend::Mps {
            system.offload_mode = OffloadMode::StagedUnload;
            changes.push("Offload Mode -> Staged Unload (Unified Memory)".to_owned());
        } else {
            system.offload_mode = OffloadMode::GroupLeaf;
            changes.push("Offload Mode -> Group Leaf Offload".to_owned());
        }
    }
    if need_vae_opts && (!system.vae_tiling || !system.vae_slicing) {
        system.vae_tiling = true;
        system.vae_slicing = true;
        changes.push("Enabled VAE Tiling & Slicing".to_owned());
    }

    changes
}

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
        static MACOS_PS_UNAVAILABLE: AtomicBool = AtomicBool::new(false);
        static MACOS_IOREG_UNAVAILABLE: AtomicBool = AtomicBool::new(false);

        let total_ram_mb = *MACOS_TOTAL_RAM_MB.get_or_init(detect_system_ram_mb);
        snap.ram_total_mb = total_ram_mb;

        if let Ok(out) = Command::new("vm_stat").output()
            && out.status.success()
            && let Some(used_mb) =
                parse_macos_vm_stat_used_mb(&String::from_utf8_lossy(&out.stdout))
        {
            snap.ram_used_mb = used_mb;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::project::WorkItem;

    fn rtx_3080_ti() -> HardwareProfile {
        parse_nvidia_smi_csv("NVIDIA GeForce RTX 3080 Ti, 12288, 8.6", 65_536).unwrap()
    }

    #[test]
    fn parses_nvidia_smi_and_classifies_rtx_3080_ti() {
        let hw = rtx_3080_ti();
        assert_eq!(hw.backend, GpuBackend::Cuda);
        assert_eq!(hw.vram_mb, 12_288);
        assert_eq!(hw.compute_cap, Some((8, 6)));
        assert!(hw.supports_bf16);
        assert!(!hw.supports_fp8);
        assert_eq!(hw.tier, HardwareTier::MidVram);
        assert!(hw.title_bar_warning().is_none());
    }

    #[test]
    fn cpu_only_and_low_vram_emit_title_bar_warnings() {
        let cpu = HardwareProfile::default();
        assert!(cpu.title_bar_warning().is_some());

        let low = parse_nvidia_smi_csv("NVIDIA GeForce RTX 2060, 6144, 7.5", 16_384).unwrap();
        assert!(!low.supports_bf16);
        assert!(low.title_bar_warning().is_some());
    }

    #[test]
    fn preflight_flags_oom_offload_and_passes_healthy_3080_ti_config() {
        let hw = rtx_3080_ti();
        let mut sys = SystemConfig {
            offload_mode: OffloadMode::SequentialCpu,
            ..SystemConfig::default()
        };

        // Healthy FLUX.2-klein setup on RTX 3080 Ti -> zero warnings.
        let step_ok = PlannedStep {
            item: WorkItem::new_image("img-1", "Shot 1"),
            resolved_inputs: Vec::new(),
            audio_resolved_inputs: Vec::new(),
            skip_unchanged_output: None,
            skip_unchanged_backup: None,
            variation_of: None,
            source_work_item_id: None,
            character_shot_id: None,
        };
        assert!(evaluate_queue_compatibility(&hw, &sys, &[step_ok]).is_empty());

        // Ideogram 4.6 with ModelCpu and no NF4 on 12 GB -> Critical warning.
        let mut ideo = WorkItem::new_image("img-2", "Ideo");
        ideo.adapter = ModelAdapter::Ideogram46;
        ideo.model_id = "ideogram-ai/Ideogram-4.6-dev".to_owned();
        sys.offload_mode = OffloadMode::ModelCpu;
        sys.quantization = QuantizationMode::None;
        let warnings = evaluate_queue_compatibility(
            &hw,
            &sys,
            &[PlannedStep {
                item: ideo,
                resolved_inputs: Vec::new(),
                audio_resolved_inputs: Vec::new(),
                skip_unchanged_output: None,
                skip_unchanged_backup: None,
                variation_of: None,
                source_work_item_id: None,
                character_shot_id: None,
            }],
        );
        assert!(
            warnings
                .iter()
                .any(|w| w.severity == WarningSeverity::Critical)
        );
    }

    #[test]
    fn preflight_flags_large_audio_models_on_low_vram() {
        let low_hw = HardwareProfile {
            backend: GpuBackend::Cuda,
            gpu_name: Some("RTX 2060".to_owned()),
            vram_mb: 6_144,
            system_ram_mb: 32_768,
            compute_cap: Some((7, 5)),
            supports_bf16: false,
            supports_fp8: false,
            unified_memory: false,
            tier: HardwareTier::LowVram,
        };
        let sys = SystemConfig {
            dtype: DTypeMode::Float16,
            offload_mode: OffloadMode::None,
            ..SystemConfig::default()
        };

        let mut vid = WorkItem::new_video("vid-a", "Clip With Audio");
        vid.adapter = ModelAdapter::Mock;
        vid.audio.enabled = true;
        vid.audio
            .select_model("facebook/musicgen-stereo-large".to_owned());

        let warnings = evaluate_queue_compatibility(
            &low_hw,
            &sys,
            &[PlannedStep {
                item: vid,
                resolved_inputs: Vec::new(),
                audio_resolved_inputs: Vec::new(),
                skip_unchanged_output: None,
                skip_unchanged_backup: None,
                variation_of: None,
                source_work_item_id: None,
                character_shot_id: None,
            }],
        );
        assert!(warnings.iter().any(|w| w.scope.contains("Audio")));
    }

    #[test]
    fn preflight_and_auto_adjust_handle_ltx_8n_plus_1_and_new_models() {
        let hw = rtx_3080_ti();
        let mut project = crate::project::Project::new("Video Test");
        let mut ltx = WorkItem::new_video("vid-ltx", "LTX Clip");
        ltx.adapter = ModelAdapter::LtxVideo;
        ltx.model_id = "Lightricks/LTX-2.5-Diffusers".to_owned();
        ltx.tuning.width = 700;
        ltx.tuning.height = 500;
        ltx.tuning.num_frames = Some(100);
        project.system.offload_mode = OffloadMode::None;
        project.work_items.push(ltx.clone());

        let warnings = evaluate_queue_compatibility(
            &hw,
            &project.system,
            &[PlannedStep {
                item: ltx,
                resolved_inputs: Vec::new(),
                audio_resolved_inputs: Vec::new(),
                skip_unchanged_output: None,
                skip_unchanged_backup: None,
                variation_of: None,
                source_work_item_id: None,
                character_shot_id: None,
            }],
        );
        assert!(warnings.iter().any(|w| w.title.contains("8n+1")));
        assert!(warnings.iter().any(|w| w.title.contains("divisible by 32")));
        assert!(
            warnings
                .iter()
                .any(|w| w.severity == WarningSeverity::Critical)
        );

        let changes = auto_adjust_project_for_preflight(&hw, &mut project, &[]);
        assert!(!changes.is_empty());
        let fixed = &project.work_items[0];
        assert_eq!(fixed.tuning.width % 32, 0);
        assert_eq!(fixed.tuning.height % 32, 0);
        let nf = fixed.tuning.num_frames.unwrap();
        assert_eq!((nf - 1) % 8, 0);
        assert_eq!(project.system.offload_mode, OffloadMode::GroupLeaf);
    }

    #[test]
    fn preflight_warns_on_wan22_ti2v_5b_last_frame_and_last_without_first() {
        let hw = rtx_3080_ti();
        let sys = SystemConfig {
            offload_mode: OffloadMode::GroupLeaf,
            vae_tiling: true,
            vae_slicing: true,
            ..Default::default()
        };

        let mut ti2v = WorkItem::new_video("vid-wan5b", "Wan 5B Bridge");
        ti2v.adapter = ModelAdapter::Wan22;
        ti2v.model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned();
        ti2v.tuning.width = 704;
        ti2v.tuning.height = 1280;
        ti2v.tuning.num_frames = Some(81);

        let w_ti2v = evaluate_queue_compatibility(
            &hw,
            &sys,
            &[PlannedStep {
                item: ti2v.clone(),
                resolved_inputs: vec![
                    crate::queue::ResolvedInput {
                        path: "assets/start.png".to_owned(),
                        role: crate::project::InputRole::FirstFrame,
                        from_work_item: None,
                    },
                    crate::queue::ResolvedInput {
                        path: "assets/end.png".to_owned(),
                        role: crate::project::InputRole::LastFrame,
                        from_work_item: None,
                    },
                ],
                audio_resolved_inputs: Vec::new(),
                skip_unchanged_output: None,
                skip_unchanged_backup: None,
                variation_of: None,
                source_work_item_id: None,
                character_shot_id: None,
            }],
        );
        assert!(
            w_ti2v
                .iter()
                .any(|w| w.title.contains("TI2V-5B ignores Last Frame")),
            "expected TI2V-5B last-frame warning, got: {w_ti2v:?}"
        );

        let mut a14b = ti2v;
        a14b.model_id = "QuantStack/Wan2.2-I2V-A14B-GGUF".to_owned();
        a14b.tuning.width = 480;
        a14b.tuning.height = 832;

        // A14B with both First + Last Frame has no last-frame warning
        let w_a14b_ok = evaluate_queue_compatibility(
            &hw,
            &sys,
            &[PlannedStep {
                item: a14b.clone(),
                resolved_inputs: vec![
                    crate::queue::ResolvedInput {
                        path: "assets/start.png".to_owned(),
                        role: crate::project::InputRole::FirstFrame,
                        from_work_item: None,
                    },
                    crate::queue::ResolvedInput {
                        path: "assets/end.png".to_owned(),
                        role: crate::project::InputRole::LastFrame,
                        from_work_item: None,
                    },
                ],
                audio_resolved_inputs: Vec::new(),
                skip_unchanged_output: None,
                skip_unchanged_backup: None,
                variation_of: None,
                source_work_item_id: None,
                character_shot_id: None,
            }],
        );
        assert!(
            !w_a14b_ok.iter().any(|w| w.title.contains("Last Frame")),
            "unexpected last-frame warning on A14B GGUF: {w_a14b_ok:?}"
        );

        // Last Frame without First Frame emits a Critical warning
        let w_missing_first = evaluate_queue_compatibility(
            &hw,
            &sys,
            &[PlannedStep {
                item: a14b,
                resolved_inputs: vec![crate::queue::ResolvedInput {
                    path: "assets/end.png".to_owned(),
                    role: crate::project::InputRole::LastFrame,
                    from_work_item: None,
                }],
                audio_resolved_inputs: Vec::new(),
                skip_unchanged_output: None,
                skip_unchanged_backup: None,
                variation_of: None,
                source_work_item_id: None,
                character_shot_id: None,
            }],
        );
        assert!(
            w_missing_first.iter().any(|w| {
                w.severity == WarningSeverity::Critical
                    && w.title.contains("Last Frame requires a First Frame")
            }),
            "expected critical warning for Last Frame without First Frame, got: {w_missing_first:?}"
        );
    }

    #[test]
    fn preflight_and_auto_adjust_guard_bitsandbytes_and_offload_on_apple_silicon_mps() {
        let m5_max_128 = HardwareProfile {
            backend: GpuBackend::Mps,
            gpu_name: Some("Apple M5 Max".to_owned()),
            vram_mb: 98_304,
            system_ram_mb: 131_072,
            compute_cap: None,
            supports_bf16: true,
            supports_fp8: false,
            unified_memory: true,
            tier: HardwareTier::Workstation,
        };

        let mut project = crate::project::Project::new("Apple MPS Test");
        project.system.offload_mode = OffloadMode::None;
        project.system.quantization = QuantizationMode::BnbNf4;

        let mut flux2_bnb = WorkItem::new_image("img-bnb", "FLUX.2 BnB");
        flux2_bnb.adapter = ModelAdapter::Flux2Dev;
        flux2_bnb.model_id = "diffusers/FLUX.2-dev-bnb-4bit".to_owned();
        project.work_items.push(flux2_bnb.clone());

        let warnings = evaluate_queue_compatibility(
            &m5_max_128,
            &project.system,
            &[PlannedStep {
                item: flux2_bnb,
                resolved_inputs: Vec::new(),
                audio_resolved_inputs: Vec::new(),
                skip_unchanged_output: None,
                skip_unchanged_backup: None,
                variation_of: None,
                source_work_item_id: None,
                character_shot_id: None,
            }],
        );
        assert!(
            warnings.iter().any(|w| {
                w.severity == WarningSeverity::Critical && w.title.contains("bitsandbytes")
            }),
            "expected Critical bitsandbytes warning on MPS, got: {warnings:?}"
        );
        assert!(
            warnings.iter().any(|w| {
                w.severity == WarningSeverity::Critical
                    && w.title.contains("diffusers/FLUX.2-dev-bnb-4bit")
            }),
            "expected Critical pre-quantized BnB repo warning on MPS, got: {warnings:?}"
        );

        let changes = auto_adjust_project_for_preflight(&m5_max_128, &mut project, &[]);
        assert_eq!(project.system.quantization, QuantizationMode::None);
        assert!(
            changes.iter().any(|c| c.contains("bitsandbytes")),
            "expected Quantization auto-fix log, got: {changes:?}"
        );

        // FLUX.2-dev BF16 without offload + without staged text encoder exceeds the 96 GB Metal
        // wired cap on a 128 GB Mac and triggers Critical preflight + StagedUnload auto-fix.
        let mut f2_proj = crate::project::Project::new("FLUX2 Dev MPS");
        f2_proj.system.offload_mode = OffloadMode::None;
        f2_proj.system.precompute_and_unload_text_encoder = false;
        let mut f2_item = WorkItem::new_image("img-f2", "FLUX.2-dev");
        f2_item.adapter = ModelAdapter::Flux2Dev;
        f2_item.model_id = "black-forest-labs/FLUX.2-dev".to_owned();
        f2_proj.work_items.push(f2_item.clone());
        let f2_warnings = evaluate_queue_compatibility(
            &m5_max_128,
            &f2_proj.system,
            &[PlannedStep {
                item: f2_item,
                resolved_inputs: Vec::new(),
                audio_resolved_inputs: Vec::new(),
                skip_unchanged_output: None,
                skip_unchanged_backup: None,
                variation_of: None,
                source_work_item_id: None,
                character_shot_id: None,
            }],
        );
        assert!(
            f2_warnings.iter().any(|w| {
                w.severity == WarningSeverity::Critical && w.title.contains("FLUX.2-dev")
            }),
            "expected Critical FLUX.2-dev BF16 memory warning on 128 GB Mac without staging, got: {f2_warnings:?}"
        );
        let _ = auto_adjust_project_for_preflight(&m5_max_128, &mut f2_proj, &[]);
        assert!(f2_proj.system.precompute_and_unload_text_encoder);
        assert_eq!(f2_proj.system.offload_mode, OffloadMode::StagedUnload);

        // On a smaller 24 GB Mac, Auto-Fix selects unified-memory StagedUnload (NOT CUDA GroupLeaf).
        let m4_24 = HardwareProfile {
            backend: GpuBackend::Mps,
            gpu_name: Some("Apple M4".to_owned()),
            vram_mb: 18_432,
            system_ram_mb: 24_576,
            compute_cap: None,
            supports_bf16: true,
            supports_fp8: false,
            unified_memory: true,
            tier: HardwareTier::MidVram,
        };
        let mut small_proj = crate::project::Project::new("Small Mac");
        small_proj.system.offload_mode = OffloadMode::None;
        let mut wan = WorkItem::new_video("vid-wan", "Wan 5B");
        wan.adapter = ModelAdapter::Wan22;
        wan.model_id = "Wan-AI/Wan2.2-TI2V-5B-Diffusers".to_owned();
        small_proj.work_items.push(wan);
        let _ = auto_adjust_project_for_preflight(&m4_24, &mut small_proj, &[]);
        assert_eq!(small_proj.system.offload_mode, OffloadMode::StagedUnload);

        // On NVIDIA CUDA, selecting DeviceMode::Mlx, Mlx4Bit, or an MLX repo emits Critical warnings
        // and Auto-Fix restores Device -> Auto and Quantization -> None.
        let cuda_hw = rtx_3080_ti();
        let mut cuda_proj = crate::project::Project::new("CUDA MLX Guard");
        cuda_proj.system.device = crate::project::DeviceMode::Mlx;
        cuda_proj.system.quantization = QuantizationMode::Mlx4Bit;
        let mut mlx_img = WorkItem::new_image("img-mlx", "MLX Shot");
        mlx_img.adapter = ModelAdapter::Flux2KleinKv;
        mlx_img.model_id = "mflux-community/FLUX.2-klein-9B-mlx-8bit".to_owned();
        cuda_proj.work_items.push(mlx_img.clone());
        let cuda_warnings = evaluate_queue_compatibility(
            &cuda_hw,
            &cuda_proj.system,
            &[PlannedStep {
                item: mlx_img,
                resolved_inputs: Vec::new(),
                audio_resolved_inputs: Vec::new(),
                skip_unchanged_output: None,
                skip_unchanged_backup: None,
                variation_of: None,
                source_work_item_id: None,
                character_shot_id: None,
            }],
        );
        assert!(cuda_warnings.iter().any(|w| {
            w.severity == WarningSeverity::Critical && w.title.contains("Apple Silicon")
        }));
        let _ = auto_adjust_project_for_preflight(&cuda_hw, &mut cuda_proj, &[]);
        assert_eq!(cuda_proj.system.device, crate::project::DeviceMode::Auto);
        assert_eq!(cuda_proj.system.quantization, QuantizationMode::None);
    }

    #[test]
    fn high_res_max_presets_and_ideogram_bounds_emit_preflight_warnings() {
        let rtx_4090 = HardwareProfile {
            backend: GpuBackend::Cuda,
            gpu_name: Some("NVIDIA GeForce RTX 4090".to_owned()),
            vram_mb: 24_576,
            system_ram_mb: 65_536,
            compute_cap: Some((8, 9)),
            supports_bf16: true,
            supports_fp8: true,
            unified_memory: false,
            tier: HardwareTier::HighVram,
        };
        let mut proj = crate::project::Project::new("Max Res Check");
        proj.system.vae_tiling = false;
        proj.system.vae_slicing = false;
        proj.system.offload_mode = OffloadMode::GroupLeaf;

        // 1. Ideogram 4.6 at exact Max (4096x4096) passes hard pipeline limits,
        //    but triggers VAE tiling + ultra-high-res warnings on 24 GB VRAM.
        let mut ok_max = WorkItem::new_image("img-id-max", "Ideogram Max");
        ok_max.adapter = ModelAdapter::Ideogram46;
        ok_max.model_id = "ideogram-ai/Ideogram-4.6-dev".to_owned();
        ok_max.tuning.width = 4096;
        ok_max.tuning.height = 4096;
        let warnings_ok = evaluate_queue_compatibility(
            &rtx_4090,
            &proj.system,
            &[PlannedStep {
                item: ok_max.clone(),
                resolved_inputs: Vec::new(),
                audio_resolved_inputs: Vec::new(),
                skip_unchanged_output: None,
                skip_unchanged_backup: None,
                variation_of: None,
                source_work_item_id: None,
                character_shot_id: None,
            }],
        );
        assert!(
            !warnings_ok
                .iter()
                .any(|w| w.title.contains("exceeds pipeline limits")),
            "4096x4096 is within Ideogram 4.6 hard limits: {warnings_ok:?}"
        );
        assert!(
            warnings_ok
                .iter()
                .any(|w| w.title.contains("VAE Tiling/Slicing disabled")),
            "expected VAE tiling warning at 4096x4096: {warnings_ok:?}"
        );
        assert!(
            warnings_ok
                .iter()
                .any(|w| w.title.contains("Ultra-high resolution")),
            "expected ultra-high-res warning on 24 GB VRAM: {warnings_ok:?}"
        );

        // 2. Ideogram 4.6 exceeding 4096*4096 triggers Critical pipeline limits warning.
        let mut over_max = ok_max.clone();
        over_max.tuning.height = 4128;
        let warnings_over = evaluate_queue_compatibility(
            &rtx_4090,
            &proj.system,
            &[PlannedStep {
                item: over_max,
                resolved_inputs: Vec::new(),
                audio_resolved_inputs: Vec::new(),
                skip_unchanged_output: None,
                skip_unchanged_backup: None,
                variation_of: None,
                source_work_item_id: None,
                character_shot_id: None,
            }],
        );
        assert!(
            warnings_over.iter().any(|w| {
                w.severity == WarningSeverity::Critical
                    && w.title.contains("exceeds pipeline limits")
            }),
            "expected Critical bounds warning for 4096x4128: {warnings_over:?}"
        );

        // 3. Auto-Fix automatically enables VAE Tiling & Slicing for >3.5 MP Max presets.
        proj.work_items.push(ok_max);
        let _ = auto_adjust_project_for_preflight(&rtx_4090, &mut proj, &[]);
        assert!(proj.system.vae_tiling && proj.system.vae_slicing);
    }

    #[test]
    fn parses_macos_ioaccelerator_apple_silicon_stats() {
        let m5_max = r#"
+-o AGXAcceleratorG17X  <class AGXAcceleratorG17X, id 0x1000006bb, registered, matched, active>
    {
      "model" = "Apple M5 Max"
      "PerformanceStatistics" = {"In use system memory (driver)"=0,"Alloc system memory"=32198819840,"Tiler Utilization %"=6,"recoveryCount"=0,"Renderer Utilization %"=93,"Device Utilization %"=95,"In use system memory"=24547950592}
    }
"#;
        let sample = parse_macos_ioaccelerator_stats(m5_max).expect("apple silicon sample");
        assert_eq!(sample.util_pct, Some(95.0));
        // 24547950592 bytes / 1048576 = 23410 MiB (must NOT match "In use system memory (driver)"=0).
        assert_eq!(sample.mem_used_mb, Some(23_410));
        assert_eq!(sample.mem_total_mb, None);

        // Fallback to Renderer Utilization % and Alloc system memory when primary keys are absent.
        let fallback = r#""PerformanceStatistics" = {"Renderer Utilization %"=42,"Alloc system memory"=8589934592}"#;
        let sample = parse_macos_ioaccelerator_stats(fallback).expect("fallback sample");
        assert_eq!(sample.util_pct, Some(42.0));
        assert_eq!(sample.mem_used_mb, Some(8_192));
        assert_eq!(sample.mem_total_mb, None);

        // Discrete macOS GPU exposing vramUsedBytes + vramFreeBytes.
        let discrete = r#""PerformanceStatistics" = {"Device Utilization %"=60,"vramUsedBytes"=4294967296,"vramFreeBytes"=4294967296}"#;
        let sample = parse_macos_ioaccelerator_stats(discrete).expect("discrete sample");
        assert_eq!(sample.util_pct, Some(60.0));
        assert_eq!(sample.mem_used_mb, Some(4_096));
        assert_eq!(sample.mem_total_mb, Some(8_192));

        // Dual-GPU output picks peak utilization and active GPU memory.
        let dual = format!("{fallback}\n{m5_max}");
        let sample = parse_macos_ioaccelerator_stats(&dual).expect("dual sample");
        assert_eq!(sample.util_pct, Some(95.0));
        assert_eq!(sample.mem_used_mb, Some(23_410));

        // Empty / sandboxed ioreg output yields None cleanly.
        assert_eq!(
            parse_macos_ioaccelerator_stats("+-o AGXAcceleratorG17X\n{\n}\n"),
            None
        );
    }

    #[test]
    fn parses_macos_ps_cpu_and_vm_stat_and_gpu_budget() {
        let ps_out = " %CPU\n  0.0\n 12.6\n 114.1\n  0.0\n";
        let pct = parse_macos_ps_cpu_pct(ps_out, 18).expect("cpu pct");
        assert!((pct - (126.7 / 18.0)).abs() < 0.05);

        // Clamps above 100% and accepts locale comma decimals.
        assert_eq!(
            parse_macos_ps_cpu_pct(" %CPU\n450,5\n450,5\n", 8),
            Some(100.0)
        );
        assert_eq!(parse_macos_ps_cpu_pct(" %CPU\n", 8), None);

        let vm_out = "\
Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                   290307.
Pages active:                                2647719.
Pages wired down:                            1809220.
Pages occupied by compressor:                 131072.
";
        let used_mb = parse_macos_vm_stat_used_mb(vm_out).expect("vm_stat used mb");
        let expected_mb = (2_647_719u64 + 1_809_220 + 131_072) * 16_384 / (1024 * 1024);
        assert_eq!(used_mb, expected_mb);
        assert_eq!(parse_macos_vm_stat_used_mb(""), None);

        // Unified memory Metal budget: default ~75% of RAM, or custom iogpu.wired_limit_mb clamped to RAM.
        assert_eq!(apple_silicon_gpu_budget_mb(131_072, None), 98_304);
        assert_eq!(apple_silicon_gpu_budget_mb(131_072, Some(0)), 98_304);
        assert_eq!(apple_silicon_gpu_budget_mb(131_072, Some(114_688)), 114_688);
        assert_eq!(apple_silicon_gpu_budget_mb(131_072, Some(200_000)), 131_072);
    }

    #[test]
    fn parses_rocm_smi_csv_by_headers_not_column_position() {
        let csv = "\
device,VRAM Total Memory (B),VRAM Total Used Memory (B),Card Series,Card Model
card0,25753026560,104857600,AMD Radeon RX 7900 XTX,0x744c
";
        let hw = parse_rocm_smi_csv(csv, 65_536).expect("rocm parsed");
        assert_eq!(hw.backend, GpuBackend::Rocm);
        assert_eq!(hw.gpu_name.as_deref(), Some("AMD Radeon RX 7900 XTX"));
        assert_eq!(hw.vram_mb, 24_560);
        assert_eq!(hw.tier, HardwareTier::HighVram);
    }

    #[test]
    fn preflight_guards_rocm_nf4_flux2_klein_4b_and_mlx_repos() {
        let rocm_hw = HardwareProfile {
            backend: GpuBackend::Rocm,
            gpu_name: Some("AMD Radeon RX 7900 XTX".to_owned()),
            vram_mb: 24_576,
            system_ram_mb: 65_536,
            compute_cap: None,
            supports_bf16: true,
            supports_fp8: false,
            unified_memory: false,
            tier: HardwareTier::HighVram,
        };
        let mut sys = SystemConfig {
            quantization: QuantizationMode::BnbNf4,
            ..Default::default()
        };
        let rocm_item = WorkItem::new_image("img-rocm", "ROCm Shot");
        let rocm_w = evaluate_queue_compatibility(
            &rocm_hw,
            &sys,
            &[PlannedStep {
                item: rocm_item,
                resolved_inputs: Vec::new(),
                audio_resolved_inputs: Vec::new(),
                skip_unchanged_output: None,
                skip_unchanged_backup: None,
                variation_of: None,
                source_work_item_id: None,
                character_shot_id: None,
            }],
        );
        assert!(
            rocm_w
                .iter()
                .any(|w| w.severity == WarningSeverity::Critical && w.title.contains("ROCm")),
            "expected Critical ROCm NF4 warning, got: {rocm_w:?}"
        );
        let changes = auto_adjust_system_and_items(&rocm_hw, &mut sys, &mut []);
        assert_eq!(sys.quantization, QuantizationMode::None);
        assert!(!changes.is_empty());

        // FLUX.2-klein-4B fits without offload on 16 GB CUDA (unlike 9B ~29 GB).
        let cuda_16 = HardwareProfile {
            backend: GpuBackend::Cuda,
            gpu_name: Some("NVIDIA GeForce RTX 4080".to_owned()),
            vram_mb: 16_384,
            system_ram_mb: 32_768,
            compute_cap: Some((8, 9)),
            supports_bf16: true,
            supports_fp8: true,
            unified_memory: false,
            tier: HardwareTier::MidVram,
        };
        let mut item_4b = WorkItem::new_image("img-4b", "Klein 4B");
        item_4b.adapter = ModelAdapter::Flux2KleinKv;
        item_4b.model_id = "black-forest-labs/FLUX.2-klein-4B".to_owned();
        let no_off_sys = SystemConfig {
            offload_mode: OffloadMode::None,
            quantization: QuantizationMode::None,
            ..Default::default()
        };
        let w_4b = evaluate_queue_compatibility(
            &cuda_16,
            &no_off_sys,
            &[PlannedStep {
                item: item_4b,
                resolved_inputs: Vec::new(),
                audio_resolved_inputs: Vec::new(),
                skip_unchanged_output: None,
                skip_unchanged_backup: None,
                variation_of: None,
                source_work_item_id: None,
                character_shot_id: None,
            }],
        );
        assert!(
            !w_4b.iter().any(|w| w.severity == WarningSeverity::Critical),
            "4B model should not emit Critical 29 GB OOM on 16 GB GPU: {w_4b:?}"
        );

        // Curated Apple Silicon MLX repo should not trigger Critical BF16 OOM warnings.
        let mps_16 = HardwareProfile {
            backend: GpuBackend::Mps,
            gpu_name: Some("Apple Silicon".to_owned()),
            vram_mb: 16_384,
            system_ram_mb: 24_576,
            compute_cap: None,
            supports_bf16: true,
            supports_fp8: false,
            unified_memory: true,
            tier: HardwareTier::MidVram,
        };
        let mut mlx_item = WorkItem::new_image("img-mlx", "Klein MLX");
        mlx_item.adapter = ModelAdapter::Flux2KleinKv;
        mlx_item.model_id = "mflux-community/FLUX.2-klein-4B-mlx-4bit".to_owned();
        let w_mlx = evaluate_queue_compatibility(
            &mps_16,
            &no_off_sys,
            &[PlannedStep {
                item: mlx_item,
                resolved_inputs: Vec::new(),
                audio_resolved_inputs: Vec::new(),
                skip_unchanged_output: None,
                skip_unchanged_backup: None,
                variation_of: None,
                source_work_item_id: None,
                character_shot_id: None,
            }],
        );
        assert!(
            !w_mlx
                .iter()
                .any(|w| w.severity == WarningSeverity::Critical),
            "MLX 4-bit repo should not trigger Critical BF16 OOM: {w_mlx:?}"
        );
    }
}
