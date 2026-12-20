//! Runtime dependency inspection and one-click installer for ligma's Python `.venv`,
//! PyTorch/diffusers packages, FFmpeg, and `llama-server`.
//! Always invoke `check_dependencies` and `install_dependencies_blocking` off the Rune UI thread.

use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::hardware::{GpuBackend, HardwareProfile};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct DependencyItem {
    pub id: Cow<'static, str>,
    pub name: Cow<'static, str>,
    pub required: bool,
    pub installed: bool,
    pub detail: String,
    pub tooltip: Cow<'static, str>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct DependencyReport {
    pub checked: bool,
    pub venv_exists: bool,
    pub python_bin_used: String,
    pub items: Vec<DependencyItem>,
}

impl DependencyReport {
    pub fn missing_required(&self) -> Vec<&DependencyItem> {
        self.items
            .iter()
            .filter(|d| d.required && !d.installed)
            .collect()
    }

    pub fn has_missing_required(&self) -> bool {
        self.checked && !self.missing_required().is_empty()
    }

    pub fn is_installed(&self, id: &str) -> bool {
        self.items.iter().any(|d| d.id == id && d.installed)
    }

    /// Short title-bar warning badge when critical runtime dependencies are missing.
    pub fn title_bar_warning(&self) -> Option<(String, String)> {
        if !self.has_missing_required() {
            return None;
        }
        let missing = self.missing_required();
        let names: Vec<&str> = missing.iter().map(|d| d.name.as_ref()).collect();
        let short = if missing.len() == 1 {
            format!("Missing {}", missing[0].name)
        } else {
            format!("Missing {} deps", missing.len())
        };
        let tip = format!(
            "Missing required runtime dependencies: {}. Click to open Settings -> Dependencies for one-click install.",
            names.join(", ")
        );
        Some((short, tip))
    }
}

#[derive(Clone, Debug)]
pub enum DepInstallEvent {
    Progress {
        step: usize,
        total: usize,
        message: String,
    },
    LogLine(String),
    Finished {
        report: DependencyReport,
        ok: bool,
        summary: String,
    },
}

fn find_venv_python() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    let local = PathBuf::from(".venv").join("Scripts").join("python.exe");
    #[cfg(not(target_os = "windows"))]
    let local = PathBuf::from(".venv").join("bin").join("python");

    if local.is_file() {
        return Some(local);
    }
    None
}

fn command_version(bin: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(bin).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let line = text
        .lines()
        .find(|l| !l.trim().is_empty())
        .or_else(|| {
            let err = String::from_utf8_lossy(&out.stderr);
            if err.trim().is_empty() {
                None
            } else {
                Some("installed")
            }
        })
        .unwrap_or("installed");
    Some(line.trim().to_owned())
}

fn probe_python_modules(python_bin: &str) -> serde_json::Map<String, serde_json::Value> {
    let script = r#"
import importlib.util, json
mods = [
    "torch", "torchaudio", "diffusers", "transformers", "accelerate",
    "PIL", "gguf", "cv2", "imageio", "imageio_ffmpeg",
    "huggingface_hub", "bitsandbytes", "ftfy",
    "soundfile", "scipy", "torchsde", "mmaudio", "av"
]
out = {}
for m in mods:
    spec = importlib.util.find_spec(m)
    if spec is None:
        out[m] = None
        continue
    try:
        mod = __import__(m)
        ver = getattr(mod, "__version__", "installed")
        if m == "torch":
            cuda = getattr(mod.cuda, "is_available", lambda: False)()
            mps = hasattr(mod.backends, "mps") and mod.backends.mps.is_available()
            tag = "cuda" if cuda else ("mps" if mps else "cpu")
            out[m] = f"{ver} ({tag})"
        else:
            out[m] = str(ver)
    except Exception as exc:
        out[m] = f"error: {exc}"
print(json.dumps(out))
"#;

    let Ok(out) = Command::new(python_bin).args(["-c", script]).output() else {
        return serde_json::Map::new();
    };
    if !out.status.success() {
        return serde_json::Map::new();
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    serde_json::from_str::<serde_json::Value>(stdout.trim())
        .ok()
        .and_then(|v| v.as_object().cloned())
        .unwrap_or_default()
}

/// Checks all required and optional runtime dependencies (Python `.venv`, PyTorch, Diffusers,
/// FFmpeg, `llama-server`, etc.). Always invoke off the Rune UI thread.
pub fn check_dependencies(configured_python: &str) -> DependencyReport {
    let venv_py = find_venv_python();
    let venv_exists = venv_py.is_some();

    let python_bin =
        if !configured_python.trim().is_empty() && Path::new(configured_python.trim()).is_file() {
            configured_python.trim().to_owned()
        } else if let Some(v) = &venv_py {
            v.display().to_string()
        } else {
            "python3".to_owned()
        };

    let py_ver = command_version(&python_bin, &["--version"]);
    let mods = if py_ver.is_some() {
        probe_python_modules(&python_bin)
    } else {
        serde_json::Map::new()
    };

    let mod_status = |key: &str| -> (bool, String) {
        match mods.get(key).and_then(|v| v.as_str()) {
            Some(ver) if !ver.starts_with("error:") => (true, ver.to_owned()),
            Some(err) => (false, err.to_owned()),
            None => (false, "not installed".to_owned()),
        }
    };

    let (torch_ok, torch_det) = mod_status("torch");
    let (diffusers_ok, diffusers_det) = mod_status("diffusers");
    let (transformers_ok, transformers_det) = mod_status("transformers");
    let (accel_ok, accel_det) = mod_status("accelerate");
    let (pil_ok, pil_det) = mod_status("PIL");
    let (gguf_ok, gguf_det) = mod_status("gguf");
    let (cv2_ok, cv2_det) = mod_status("cv2");
    let (imageio_ok, _imageio_det) = mod_status("imageio");
    let (imageio_ff_ok, imageio_ff_det) = mod_status("imageio_ffmpeg");
    let (bnb_ok, bnb_det) = mod_status("bitsandbytes");
    let (ftfy_ok, ftfy_det) = mod_status("ftfy");
    let (sf_ok, sf_det) = mod_status("soundfile");
    let (scipy_ok, scipy_det) = mod_status("scipy");
    let (sde_ok, _sde_det) = mod_status("torchsde");
    let (mmaudio_ok, mmaudio_det) = mod_status("mmaudio");
    let audio_io_ok = sf_ok && scipy_ok;
    let audio_io_det = if audio_io_ok && sde_ok {
        format!("soundfile {sf_det}, scipy {scipy_det}, torchsde")
    } else if audio_io_ok {
        format!("soundfile {sf_det}, scipy {scipy_det} (torchsde optional)")
    } else {
        "missing soundfile/scipy (click Install)".to_owned()
    };

    let sys_ffmpeg = command_version("ffmpeg", &["-version"])
        .map(|l| l.split_whitespace().take(3).collect::<Vec<_>>().join(" "));
    let ffmpeg_ok = sys_ffmpeg.is_some() || imageio_ff_ok;
    let ffmpeg_det = match (sys_ffmpeg, imageio_ff_ok) {
        (Some(v), _) => v,
        (None, true) => format!("bundled via imageio-ffmpeg ({imageio_ff_det})"),
        (None, false) => "not installed".to_owned(),
    };

    let llama_ver = command_version("llama-server", &["--version"]);
    let llama_ok = llama_ver.is_some();

    let items = vec![
        DependencyItem {
            id: Cow::Borrowed("venv"),
            name: Cow::Borrowed("Python .venv"),
            required: true,
            installed: venv_exists || torch_ok,
            detail: if venv_exists {
                py_ver.clone().unwrap_or_else(|| ".venv ready".to_owned())
            } else if torch_ok {
                format!("custom env ({})", py_ver.unwrap_or_default())
            } else {
                "missing .venv/ (click Install to create)".to_owned()
            },
            tooltip: Cow::Borrowed(
                "Isolated repo-local Python virtual environment (.venv/) holding PyTorch and diffusers without polluting your system Python.",
            ),
        },
        DependencyItem {
            id: Cow::Borrowed("torch"),
            name: Cow::Borrowed("PyTorch (torch)"),
            required: true,
            installed: torch_ok,
            detail: torch_det,
            tooltip: Cow::Borrowed(
                "Core GPU tensor engine powering all local image and video diffusion models (CUDA on Linux, MPS on Apple Silicon).",
            ),
        },
        DependencyItem {
            id: Cow::Borrowed("diffusers"),
            name: Cow::Borrowed("Diffusers"),
            required: true,
            installed: diffusers_ok,
            detail: diffusers_det,
            tooltip: Cow::Borrowed(
                "Hugging Face diffusion pipeline library (FLUX.2, FLUX.1/Kontext, Ideogram 4.6, Qwen-Image/Edit, Z-Image, SDXL, SD 3.5, SD 1.5, HiDream-I1, Wan 2.2, LTX-2/LTX-Video, HunyuanVideo, CogVideoX).",
            ),
        },
        DependencyItem {
            id: Cow::Borrowed("transformers"),
            name: Cow::Borrowed("Transformers"),
            required: true,
            installed: transformers_ok,
            detail: transformers_det,
            tooltip: Cow::Borrowed(
                "Text and Vision-Language encoders (Qwen3, Qwen3-VL, Qwen2.5-VL, UMT5-XXL) used inside diffusion pipelines.",
            ),
        },
        DependencyItem {
            id: Cow::Borrowed("accelerate"),
            name: Cow::Borrowed("Accelerate"),
            required: true,
            installed: accel_ok,
            detail: accel_det,
            tooltip: Cow::Borrowed(
                "Handles CPU/GPU offloading (Sequential, Group Leaf, Model CPU Offload) so large models fit on 12–16 GB GPUs.",
            ),
        },
        DependencyItem {
            id: Cow::Borrowed("pillow"),
            name: Cow::Borrowed("Pillow (PIL)"),
            required: true,
            installed: pil_ok,
            detail: pil_det,
            tooltip: Cow::Borrowed(
                "Loads, converts to RGB, resizes reference images to 16/32 px grids, and saves PNG outputs.",
            ),
        },
        DependencyItem {
            id: Cow::Borrowed("ffmpeg"),
            name: Cow::Borrowed("FFmpeg / Video I/O"),
            required: true,
            installed: ffmpeg_ok && imageio_ok,
            detail: if !imageio_ok {
                format!("imageio missing (ffmpeg: {ffmpeg_det})")
            } else {
                ffmpeg_det
            },
            tooltip: Cow::Borrowed(
                "Encodes Wan 2.2 frame sequences to MP4 (via imageio + imageio-ffmpeg) and performs lossless video concatenation.",
            ),
        },
        DependencyItem {
            id: Cow::Borrowed("ftfy"),
            name: Cow::Borrowed("ftfy (Prompt Cleaner)"),
            required: true,
            installed: ftfy_ok,
            detail: ftfy_det,
            tooltip: Cow::Borrowed(
                "Unicode text cleaner required by Diffusers Wan 2.2 / Wan 2.1 video pipelines (avoids NameError: name 'ftfy' is not defined).",
            ),
        },
        DependencyItem {
            id: Cow::Borrowed("gguf"),
            name: Cow::Borrowed("GGUF Loader"),
            required: false,
            installed: gguf_ok,
            detail: gguf_det,
            tooltip: Cow::Borrowed(
                "Required for quantized GGUF diffusion checkpoints such as Qwen-Image-Edit-2511-GGUF and Wan2.2-GGUF.",
            ),
        },
        DependencyItem {
            id: Cow::Borrowed("opencv"),
            name: Cow::Borrowed("OpenCV (cv2)"),
            required: false,
            installed: cv2_ok,
            detail: cv2_det,
            tooltip: Cow::Borrowed(
                "Required by Ideogram 4.6 image preprocessing and video frame utilities.",
            ),
        },
        DependencyItem {
            id: Cow::Borrowed("bitsandbytes"),
            name: Cow::Borrowed("BitsAndBytes (NF4)"),
            required: false,
            installed: bnb_ok,
            detail: bnb_det,
            tooltip: Cow::Borrowed(
                "Optional 4-bit NF4 quantization library for fitting Ideogram 4.6 and FLUX.2 comfortably into 12–16 GB NVIDIA VRAM.",
            ),
        },
        DependencyItem {
            id: Cow::Borrowed("llama_server"),
            name: Cow::Borrowed("llama-server (llama.cpp)"),
            required: false,
            installed: llama_ok,
            detail: llama_ver.unwrap_or_else(|| "not on PATH (optional)".to_owned()),
            tooltip: Cow::Borrowed(
                "Optional local GGUF LLM server used for Phase 1 prompt expansion before image/video generation.",
            ),
        },
        DependencyItem {
            id: Cow::Borrowed("audio_io"),
            name: Cow::Borrowed("Audio I/O (soundfile + scipy)"),
            required: false,
            installed: audio_io_ok,
            detail: audio_io_det,
            tooltip: Cow::Borrowed(
                "Required for audio generation adapters (Stable Audio Open, AudioLDM 2, MusicGen, Bark) and WAV/reference loading.",
            ),
        },
        DependencyItem {
            id: Cow::Borrowed("mmaudio"),
            name: Cow::Borrowed("MMAudio (V2A Foley)"),
            required: false,
            installed: mmaudio_ok,
            detail: if mmaudio_ok {
                mmaudio_det
            } else {
                "optional (pip install git+https://github.com/hkchengrex/MMAudio.git)".to_owned()
            },
            tooltip: Cow::Borrowed(
                "Optional Video-to-Audio Foley package for frame-synced sound generation (`hkchengrex/MMAudio`).",
            ),
        },
    ];

    #[cfg(target_os = "linux")]
    let mut items = items;
    #[cfg(target_os = "linux")]
    {
        let gst_ver = command_version("gst-inspect-1.0", &["--version"]);
        let gst_h264 = command_version("gst-inspect-1.0", &["avdec_h264"]).is_some()
            || command_version("gst-inspect-1.0", &["vah264dec"]).is_some()
            || command_version("gst-inspect-1.0", &["nvh264dec"]).is_some();
        let gst_ok = gst_ver.is_some() && gst_h264;
        let gst_det = match (gst_ver, gst_h264) {
            (Some(v), true) => format!("{v} (H.264 ready)"),
            (Some(v), false) => format!("{v} (missing gst-libav / H.264 plugin)"),
            (None, _) => {
                "missing (install gstreamer + gst-plugins-good/bad + gst-libav)".to_owned()
            }
        };
        items.push(DependencyItem {
            id: Cow::Borrowed("gstreamer"),
            name: Cow::Borrowed("GStreamer 1.0 (Video Preview)"),
            required: false,
            installed: gst_ok,
            detail: gst_det,
            tooltip: Cow::Borrowed(
                "Runtime-loaded via dlopen on Linux for hardware-accelerated native MP4 video + audio preview inside ligma.",
            ),
        });
    }

    DependencyReport {
        checked: true,
        venv_exists,
        python_bin_used: python_bin,
        items,
    }
}

fn run_streaming_step<F>(
    bin: &str,
    args: &[&str],
    cancel: &Arc<AtomicBool>,
    on_line: &mut F,
) -> Result<(), String>
where
    F: FnMut(String),
{
    on_line(format!("$ {} {}", bin, args.join(" ")));
    let mut cmd = Command::new(bin);
    cmd.args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to start `{bin}`: {e}"))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    // Drain stderr on a helper thread while streaming stdout so pipes never deadlock.
    let stderr_handle = stderr.map(|err_pipe| {
        std::thread::spawn(move || {
            let mut lines = Vec::new();
            for line in BufReader::new(err_pipe).lines().map_while(Result::ok) {
                lines.push(line);
            }
            lines
        })
    });

    if let Some(out_pipe) = stdout {
        for line in BufReader::new(out_pipe).lines().map_while(Result::ok) {
            if cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                return Err("Installation cancelled by user".to_owned());
            }
            if !line.trim().is_empty() {
                on_line(line);
            }
        }
    }

    let status = child
        .wait()
        .map_err(|e| format!("Failed waiting for `{bin}`: {e}"))?;
    let err_lines = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();
    for line in err_lines.iter().rev().take(12).rev() {
        if !line.trim().is_empty() {
            on_line(line.clone());
        }
    }

    if !status.success() {
        let tail = err_lines
            .iter()
            .rev()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join(" | ");
        return Err(format!(
            "`{bin}` exited with code {:?}: {tail}",
            status.code()
        ));
    }
    Ok(())
}

/// Picks the best Python interpreter on the system for creating `.venv` (prefers 3.12/3.13
/// when installed alongside bleeding-edge 3.14, otherwise uses `python3`).
fn pick_bootstrap_python() -> String {
    for cand in ["python3.12", "python3.13", "python3.11", "python3"] {
        if command_version(cand, &["--version"]).is_some() {
            return cand.to_owned();
        }
    }
    "python3".to_owned()
}

/// One-click installer creating `.venv/` and installing PyTorch, Diffusers, Transformers,
/// Accelerate, Pillow, GGUF, OpenCV, ImageIO + bundled FFmpeg, and (on Linux CUDA) BitsAndBytes.
/// Always invoke off the Rune UI thread.
pub fn install_dependencies_blocking<F>(
    hw: &HardwareProfile,
    cancel: &Arc<AtomicBool>,
    mut on_event: F,
) where
    F: FnMut(DepInstallEvent),
{
    let total_steps = 5usize;
    let emit_progress = |step: usize, msg: &str, cb: &mut F| {
        cb(DepInstallEvent::Progress {
            step,
            total: total_steps,
            message: msg.to_owned(),
        });
    };

    // Step 1: Create `.venv` if missing.
    emit_progress(1, "Creating Python .venv...", &mut on_event);
    let venv_py = match find_venv_python() {
        Some(p) => {
            on_event(DepInstallEvent::LogLine(format!(
                "Using existing {}",
                p.display()
            )));
            p
        }
        None => {
            let boot_py = pick_bootstrap_python();
            if let Err(err) =
                run_streaming_step(&boot_py, &["-m", "venv", ".venv"], cancel, &mut |line| {
                    on_event(DepInstallEvent::LogLine(line))
                })
            {
                let report = check_dependencies(".venv/bin/python");
                on_event(DepInstallEvent::Finished {
                    report,
                    ok: false,
                    summary: format!("Failed to create .venv: {err}"),
                });
                return;
            }
            match find_venv_python() {
                Some(p) => p,
                None => {
                    let report = check_dependencies(".venv/bin/python");
                    on_event(DepInstallEvent::Finished {
                        report,
                        ok: false,
                        summary: ".venv created but python executable was not found".to_owned(),
                    });
                    return;
                }
            }
        }
    };
    let py = venv_py.display().to_string();

    // Step 2: Upgrade pip.
    emit_progress(2, "Upgrading pip inside .venv...", &mut on_event);
    if let Err(err) = run_streaming_step(
        &py,
        &["-m", "pip", "install", "--upgrade", "pip"],
        cancel,
        &mut |line| on_event(DepInstallEvent::LogLine(line)),
    ) {
        let report = check_dependencies(&py);
        on_event(DepInstallEvent::Finished {
            report,
            ok: false,
            summary: format!("pip upgrade failed: {err}"),
        });
        return;
    }

    // Step 3: Install PyTorch matching detected GPU backend.
    emit_progress(
        3,
        &format!("Installing PyTorch for {}...", hw.backend.label()),
        &mut on_event,
    );
    let torch_args: Vec<&str> = match hw.backend {
        GpuBackend::Cuda => vec![
            "-m",
            "pip",
            "install",
            "--upgrade",
            "torch",
            "torchvision",
            "torchaudio",
        ],
        GpuBackend::Rocm => vec![
            "-m",
            "pip",
            "install",
            "--upgrade",
            "torch",
            "torchvision",
            "torchaudio",
            "--index-url",
            "https://download.pytorch.org/whl/rocm6.2",
        ],
        GpuBackend::Mps | GpuBackend::CpuOnly => {
            vec![
                "-m",
                "pip",
                "install",
                "--upgrade",
                "torch",
                "torchvision",
                "torchaudio",
            ]
        }
    };
    if let Err(err) = run_streaming_step(&py, &torch_args, cancel, &mut |line| {
        on_event(DepInstallEvent::LogLine(line))
    }) {
        let report = check_dependencies(&py);
        on_event(DepInstallEvent::Finished {
            report,
            ok: false,
            summary: format!("PyTorch install failed: {err}"),
        });
        return;
    }

    // Step 4: Install core diffusion, vision, GGUF, and video/FFmpeg packages.
    emit_progress(
        4,
        "Installing diffusers, transformers, accelerate, GGUF, OpenCV, and imageio-ffmpeg...",
        &mut on_event,
    );
    let mut pkg_args = vec![
        "-m",
        "pip",
        "install",
        "--upgrade",
        "git+https://github.com/huggingface/diffusers.git",
        "transformers",
        "accelerate",
        "pillow",
        "gguf",
        "opencv-python",
        "imageio",
        "imageio-ffmpeg",
        "huggingface_hub",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "peft",
        "ftfy",
        "soundfile",
        "scipy",
        "torchsde",
        "av",
    ];
    if hw.backend == GpuBackend::Cuda && cfg!(target_os = "linux") {
        pkg_args.push("bitsandbytes");
    }
    if let Err(err) = run_streaming_step(&py, &pkg_args, cancel, &mut |line| {
        on_event(DepInstallEvent::LogLine(line))
    }) {
        let report = check_dependencies(&py);
        on_event(DepInstallEvent::Finished {
            report,
            ok: false,
            summary: format!("Diffusers/runtime packages install failed: {err}"),
        });
        return;
    }

    // Step 5: Optional macOS Homebrew install for system ffmpeg / llama.cpp if missing.
    emit_progress(5, "Verifying installed dependencies...", &mut on_event);
    #[cfg(target_os = "macos")]
    {
        if command_version("ffmpeg", &["-version"]).is_none()
            && command_version("brew", &["--version"]).is_some()
        {
            let _ = run_streaming_step("brew", &["install", "ffmpeg"], cancel, &mut |line| {
                on_event(DepInstallEvent::LogLine(line))
            });
        }
    }

    let report = check_dependencies(&py);
    let missing_count = report.missing_required().len();
    let (ok, summary) = if missing_count == 0 {
        (
            true,
            "All required Python, PyTorch, Diffusers, and FFmpeg dependencies are installed!"
                .to_owned(),
        )
    } else {
        (
            false,
            format!(
                "Install finished, but {missing_count} required dependency check(s) still failed. Review logs above."
            ),
        )
    };
    on_event(DepInstallEvent::Finished {
        report,
        ok,
        summary,
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_required_triggers_title_bar_warning() {
        let report = DependencyReport {
            checked: true,
            venv_exists: false,
            python_bin_used: "python3".to_owned(),
            items: vec![
                DependencyItem {
                    id: Cow::Borrowed("torch"),
                    name: Cow::Borrowed("PyTorch (torch)"),
                    required: true,
                    installed: false,
                    detail: "not installed".to_owned(),
                    tooltip: Cow::Borrowed(""),
                },
                DependencyItem {
                    id: Cow::Borrowed("llama_server"),
                    name: Cow::Borrowed("llama-server"),
                    required: false,
                    installed: false,
                    detail: "not installed".to_owned(),
                    tooltip: Cow::Borrowed(""),
                },
            ],
        };
        assert!(report.has_missing_required());
        let (badge, tip) = report.title_bar_warning().unwrap();
        assert!(badge.contains("PyTorch"));
        assert!(tip.contains("Settings"));
    }
}
