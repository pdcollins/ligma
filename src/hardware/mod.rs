//! Cross-platform hardware detection (GPU, VRAM, compute capability, system RAM),
//! common GPU capability catalog, and queue-time settings compatibility evaluator.
//! Always invoke `detect_hardware()` off the Rune UI thread.

use serde::{Deserialize, Serialize};

mod auto_adjust;
mod compatibility;
mod detect;
mod telemetry;

#[cfg(test)]
mod tests;

pub use auto_adjust::{auto_adjust_project_for_preflight, auto_adjust_queued_items_for_preflight};
pub use compatibility::{PreflightWarning, WarningSeverity, evaluate_queue_compatibility};
#[cfg(any(target_os = "macos", test))]
pub use detect::apple_silicon_gpu_budget_mb;
#[cfg(test)]
pub use detect::parse_rocm_smi_csv;
pub use detect::{detect_hardware, parse_nvidia_smi_csv};
pub use telemetry::{SystemUsageSnapshot, sample_system_usage};
#[cfg(test)]
pub use telemetry::{
    parse_macos_ioaccelerator_stats, parse_macos_ps_cpu_pct, parse_macos_vm_stat_used_mb,
};

#[cfg(test)]
pub(crate) use auto_adjust::auto_adjust_system_and_items;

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
