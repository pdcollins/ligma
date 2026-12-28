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
    /// Populated by `Check` when a newer PyPI version or upstream git commit is available.
    #[serde(default)]
    pub update_available: Option<String>,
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

    pub fn outdated_count(&self) -> usize {
        self.items
            .iter()
            .filter(|d| d.installed && d.update_available.is_some())
            .count()
    }

    pub fn has_missing_optional_python(&self) -> bool {
        self.checked
            && self.items.iter().any(|d| {
                !d.required
                    && !d.installed
                    && matches!(
                        d.id.as_ref(),
                        "gguf"
                            | "opencv"
                            | "spandrel"
                            | "audio_io"
                            | "mmaudio"
                            | "hunyuan_foley"
                            | "tangoflux"
                            | "bitsandbytes"
                            | "mlx"
                            | "mflux"
                            | "mlx_audio"
                            | "mlx_video"
                    )
            })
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

/// Returns the target `.venv` directory: repo-local `.venv` when running inside a checkout
/// containing `worker/main.py`, otherwise an OS-appropriate writable app-data directory
/// (avoiding read-only `/` when launched via macOS `Ligma.app`).
pub fn default_venv_dir() -> PathBuf {
    if Path::new("worker").join("main.py").is_file() {
        return PathBuf::from(".venv");
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = crate::config::user_home_dir() {
            return home
                .join("Library")
                .join("Application Support")
                .join("ligma")
                .join(".venv");
        }
    }
    #[cfg(target_os = "linux")]
    {
        if let Some(xdg) = std::env::var_os("XDG_DATA_HOME")
            && !xdg.is_empty()
        {
            return PathBuf::from(xdg).join("ligma").join(".venv");
        }
        if let Some(home) = crate::config::user_home_dir() {
            return home
                .join(".local")
                .join("share")
                .join("ligma")
                .join(".venv");
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Some(local) = std::env::var_os("LOCALAPPDATA")
            && !local.is_empty()
        {
            return PathBuf::from(local).join("ligma").join(".venv");
        }
        if let Some(home) = crate::config::user_home_dir() {
            return home.join(".ligma").join(".venv");
        }
    }
    PathBuf::from(".venv")
}

pub fn venv_python_path(venv_dir: &Path) -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        venv_dir.join("Scripts").join("python.exe")
    }
    #[cfg(not(target_os = "windows"))]
    {
        venv_dir.join("bin").join("python")
    }
}

pub fn find_venv_python() -> Option<PathBuf> {
    let local = venv_python_path(Path::new(".venv"));
    if local.is_file() {
        return Some(local);
    }
    let app_venv = venv_python_path(&default_venv_dir());
    if app_venv.is_file() {
        return Some(app_venv);
    }
    None
}

/// Suppresses console window flashing on Windows GUI builds for background child processes.
pub(crate) fn configure_background_command(cmd: &mut Command) {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(target_os = "windows"))]
    let _ = cmd;
}

/// Resolves an executable name, checking standard Homebrew paths on macOS so packaged
/// `.app` bundles launched from Finder/Spotlight find `ffmpeg`, `llama-server`, and `brew`.
pub(crate) fn resolve_executable_path(bin: &str) -> String {
    #[cfg(target_os = "macos")]
    {
        let p = Path::new(bin);
        if p.components().count() == 1 && !p.is_absolute() {
            for prefix in ["/opt/homebrew/bin", "/usr/local/bin"] {
                let candidate = Path::new(prefix).join(bin);
                if candidate.is_file() {
                    return candidate.to_string_lossy().into_owned();
                }
            }
        }
    }
    bin.to_owned()
}

fn run_command_with_timeout(
    cmd: &mut Command,
    timeout: std::time::Duration,
) -> Option<std::process::Output> {
    configure_background_command(cmd);
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().ok()?;
    let mut stdout_pipe = child.stdout.take();
    let mut stderr_pipe = child.stderr.take();
    let out_handle = std::thread::spawn(move || {
        use std::io::Read as _;
        let mut buf = Vec::new();
        if let Some(ref mut p) = stdout_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });
    let err_handle = std::thread::spawn(move || {
        use std::io::Read as _;
        let mut buf = Vec::new();
        if let Some(ref mut p) = stderr_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });
    let deadline = std::time::Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = out_handle.join();
                let _ = err_handle.join();
                return None;
            }
        }
    };
    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();
    Some(std::process::Output {
        status,
        stdout,
        stderr,
    })
}

fn command_version(bin: &str, args: &[&str]) -> Option<String> {
    let resolved = resolve_executable_path(bin);
    let mut cmd = Command::new(resolved);
    cmd.args(args);
    let out = run_command_with_timeout(&mut cmd, std::time::Duration::from_secs(10))?;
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

const PYTHON_PROBE_SCRIPT: &str = r#"
import importlib.metadata, importlib.util, json
mods = [
    "torch", "torchaudio", "diffusers", "transformers", "accelerate", "peft",
    "PIL", "gguf", "cv2", "imageio", "imageio_ffmpeg",
    "huggingface_hub", "bitsandbytes", "ftfy",
    "spandrel", "spandrel_extra_arches",
    "soundfile", "scipy", "torchsde", "librosa", "av",
    "mmaudio", "hunyuanvideo_foley", "tangoflux",
    "mlx", "mflux", "mlx_audio", "mlx_video"
]
mlx_meta_dists = {
    "mlx": ("mlx",),
    "mflux": ("mflux",),
    "mlx_audio": ("mlx-audio",),
    "mlx_video": ("mlx-video-with-audio", "mlx-video"),
}
out = {}
for m in mods:
    spec = importlib.util.find_spec(m)
    if spec is None:
        out[m] = None
        continue
    if m in mlx_meta_dists:
        if m == "mlx" and importlib.util.find_spec("mlx.core") is None:
            out[m] = "error: mlx.core extension missing"
            continue
        ver = None
        for dist_name in mlx_meta_dists[m]:
            try:
                ver = importlib.metadata.version(dist_name)
                if ver:
                    break
            except Exception:
                continue
        out[m] = str(ver or "installed")
        continue
    try:
        if m == "hunyuanvideo_foley":
            _torch = __import__("torch")
            if hasattr(_torch, "jit") and not hasattr(_torch.jit, "script"):
                _torch.jit.script = lambda fn, *a, **kw: fn
            try:
                _tpu = __import__("transformers.pytorch_utils", fromlist=["*"])
                if not hasattr(_tpu, "find_pruneable_heads_and_indices"):
                    _tpu.find_pruneable_heads_and_indices = lambda h, n, s, a: (set(), None)
                if not hasattr(_tpu, "prune_linear_layer"):
                    _tpu.prune_linear_layer = lambda l, i, dim=0: l
            except Exception:
                pass
        mod = __import__(m)
        ver = getattr(mod, "__version__", "installed")
        if m == "mmaudio":
            __import__("mmaudio.eval_utils")
            __import__("mmaudio.model.flow_matching")
            __import__("mmaudio.model.networks")
            __import__("mmaudio.model.utils.features_utils")
            out[m] = str(ver)
        elif m == "hunyuanvideo_foley":
            __import__("hunyuanvideo_foley.utils.model_utils")
            __import__("hunyuanvideo_foley.utils.feature_utils")
            out[m] = str(ver)
        elif m == "tangoflux":
            if not hasattr(mod, "TangoFluxInference"):
                raise ImportError("tangoflux.TangoFluxInference unavailable")
            out[m] = str(ver)
        elif m == "torch":
            cuda = getattr(mod.cuda, "is_available", lambda: False)()
            mps = hasattr(mod.backends, "mps") and mod.backends.mps.is_available()
            tag = "cuda" if cuda else ("mps" if mps else "cpu")
            out[m] = f"{ver} ({tag})"
        else:
            out[m] = str(ver)
    except Exception as exc:
        out[m] = f"error: {exc}"
git_pkgs = {}
for dist_name in ("diffusers", "mmaudio", "hunyuanvideo-foley", "audiotools", "tangoflux"):
    try:
        dist = importlib.metadata.distribution(dist_name)
        raw = dist.read_text("direct_url.json")
        if raw:
            info = json.loads(raw)
            vcs = info.get("vcs_info") or {}
            if info.get("url") and vcs.get("commit_id"):
                git_pkgs[dist_name] = {"url": info["url"], "commit": vcs["commit_id"]}
    except Exception:
        pass
out["__git_pkgs__"] = git_pkgs
print(json.dumps(out))
"#;

fn probe_python_modules(python_bin: &str) -> serde_json::Map<String, serde_json::Value> {
    let mut cmd = Command::new(python_bin);
    cmd.args(["-c", PYTHON_PROBE_SCRIPT]);
    let Some(out) = run_command_with_timeout(&mut cmd, std::time::Duration::from_secs(25)) else {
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

/// Parses `pip list --outdated --format=json` output into a lowercased `package -> latest_version` map.
pub fn parse_pip_outdated_json(stdout: &str) -> std::collections::BTreeMap<String, String> {
    let mut map = std::collections::BTreeMap::new();
    let Ok(items) = serde_json::from_str::<Vec<serde_json::Value>>(stdout.trim()) else {
        return map;
    };
    for item in items {
        let Some(name) = item.get("name").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(latest) = item.get("latest_version").and_then(|v| v.as_str()) else {
            continue;
        };
        let norm = name.trim().to_ascii_lowercase().replace('_', "-");
        if !norm.is_empty() && !latest.trim().is_empty() {
            map.insert(norm, latest.trim().to_owned());
        }
    }
    map
}

/// Parses `git ls-remote <url> HEAD` stdout and returns the 40-char commit SHA.
pub fn parse_git_ls_remote_head(stdout: &str) -> Option<String> {
    let first = stdout.lines().find(|l| !l.trim().is_empty())?;
    let sha = first.split_whitespace().next()?.trim();
    if sha.len() >= 7 && sha.chars().all(|c| c.is_ascii_hexdigit()) {
        Some(sha.to_owned())
    } else {
        None
    }
}

fn check_pip_outdated(python_bin: &str) -> std::collections::BTreeMap<String, String> {
    let mut cmd = Command::new(python_bin);
    cmd.args(["-m", "pip", "list", "--outdated", "--format=json"]);
    let Some(out) = run_command_with_timeout(&mut cmd, std::time::Duration::from_secs(30)) else {
        return std::collections::BTreeMap::new();
    };
    if !out.status.success() {
        return std::collections::BTreeMap::new();
    }
    parse_pip_outdated_json(&String::from_utf8_lossy(&out.stdout))
}

fn check_git_package_update(
    mods: &serde_json::Map<String, serde_json::Value>,
    pkg: &str,
) -> Option<String> {
    let entry = mods.get("__git_pkgs__")?.get(pkg)?;
    let url = entry.get("url")?.as_str()?;
    let installed_sha = entry.get("commit")?.as_str()?;
    let mut cmd = Command::new("git");
    configure_background_command(&mut cmd);
    let mut child = cmd
        .env("GIT_TERMINAL_PROMPT", "0")
        .args(["ls-remote", "--", url, "HEAD"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    let mut stdout_pipe = child.stdout.take();
    let reader_handle = std::thread::spawn(move || {
        use std::io::Read as _;
        let mut buf = Vec::new();
        if let Some(ref mut p) = stdout_pipe {
            let _ = p.read_to_end(&mut buf);
        }
        buf
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(40));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = reader_handle.join();
                return None;
            }
        }
    };
    let stdout_bytes = reader_handle.join().unwrap_or_default();
    if !status.success() {
        return None;
    }
    let remote_sha = parse_git_ls_remote_head(&String::from_utf8_lossy(&stdout_bytes))?;
    if !remote_sha.eq_ignore_ascii_case(installed_sha) {
        let short: String = remote_sha.chars().take(7).collect();
        Some(format!("git {short}"))
    } else {
        None
    }
}

/// Fast local check of all required and optional runtime dependencies (used at startup).
pub fn check_dependencies(configured_python: &str) -> DependencyReport {
    check_dependencies_with_updates(configured_python, false)
}

/// Checks all required and optional runtime dependencies, optionally querying PyPI & git
/// upstreams (`check_updates = true`) to flag packages with newer releases available.
/// Always invoke off the Rune UI thread.
pub fn check_dependencies_with_updates(
    configured_python: &str,
    check_updates: bool,
) -> DependencyReport {
    let venv_py = find_venv_python();
    let venv_exists = venv_py.is_some();

    let python_bin =
        if !configured_python.trim().is_empty() && Path::new(configured_python.trim()).is_file() {
            configured_python.trim().to_owned()
        } else if let Some(v) = &venv_py {
            v.display().to_string()
        } else if cfg!(target_os = "windows") {
            "python".to_owned()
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
    let (torchaudio_ok, torchaudio_det) = mod_status("torchaudio");
    let (diffusers_ok, diffusers_det) = mod_status("diffusers");
    let (transformers_ok, transformers_det) = mod_status("transformers");
    let (accel_ok, accel_det) = mod_status("accelerate");
    let (peft_ok, peft_det) = mod_status("peft");
    let (hf_hub_ok, hf_hub_det) = mod_status("huggingface_hub");
    let (pil_ok, pil_det) = mod_status("PIL");
    let (gguf_ok, gguf_det) = mod_status("gguf");
    let (cv2_ok, cv2_det) = mod_status("cv2");
    let (imageio_ok, _imageio_det) = mod_status("imageio");
    let (imageio_ff_ok, imageio_ff_det) = mod_status("imageio_ffmpeg");
    let (bnb_ok, bnb_det) = mod_status("bitsandbytes");
    let (ftfy_ok, ftfy_det) = mod_status("ftfy");
    let (spandrel_ok, spandrel_det) = mod_status("spandrel");
    let (spandrel_extra_ok, _) = mod_status("spandrel_extra_arches");
    let (sf_ok, sf_det) = mod_status("soundfile");
    let (scipy_ok, scipy_det) = mod_status("scipy");
    let (sde_ok, _sde_det) = mod_status("torchsde");
    let (librosa_ok, _librosa_det) = mod_status("librosa");
    let (av_ok, av_det) = mod_status("av");
    let (mmaudio_ok, mmaudio_det) = mod_status("mmaudio");
    let (hvf_ok, hvf_det) = mod_status("hunyuanvideo_foley");
    let (tangoflux_ok, tangoflux_det) = mod_status("tangoflux");
    #[cfg(target_os = "macos")]
    let (mlx_ok, mlx_det) = mod_status("mlx");
    #[cfg(target_os = "macos")]
    let (mflux_ok, mflux_det) = mod_status("mflux");
    #[cfg(target_os = "macos")]
    let (mlx_audio_ok, mlx_audio_det) = mod_status("mlx_audio");
    #[cfg(target_os = "macos")]
    let (mlx_video_ok, mlx_video_det) = mod_status("mlx_video");
    let audio_io_ok = sf_ok && scipy_ok && sde_ok && librosa_ok && av_ok && torchaudio_ok;
    let audio_io_det = if audio_io_ok {
        format!(
            "soundfile {sf_det}, scipy {scipy_det}, torchsde, librosa, av {av_det}, torchaudio {torchaudio_det}"
        )
    } else {
        let mut missing = Vec::new();
        if !sf_ok {
            missing.push("soundfile");
        }
        if !scipy_ok {
            missing.push("scipy");
        }
        if !sde_ok {
            missing.push("torchsde");
        }
        if !librosa_ok {
            missing.push("librosa");
        }
        if !av_ok {
            missing.push("av");
        }
        if !torchaudio_ok {
            missing.push("torchaudio");
        }
        format!("missing {} (click Install)", missing.join("/"))
    };

    let outdated_pypi = if check_updates && py_ver.is_some() {
        check_pip_outdated(&python_bin)
    } else {
        std::collections::BTreeMap::new()
    };
    let find_pypi_update = |pkgs: &[&str]| -> Option<String> {
        for &p in pkgs {
            if let Some(ver) = outdated_pypi.get(p) {
                return Some(ver.clone());
            }
        }
        None
    };
    let diffusers_update = if check_updates && diffusers_ok {
        check_git_package_update(&mods, "diffusers").or_else(|| find_pypi_update(&["diffusers"]))
    } else {
        None
    };
    let mmaudio_update = if check_updates && mmaudio_ok {
        check_git_package_update(&mods, "mmaudio").or_else(|| find_pypi_update(&["mmaudio"]))
    } else {
        None
    };
    let hvf_update = if check_updates && hvf_ok {
        check_git_package_update(&mods, "hunyuanvideo-foley")
            .or_else(|| check_git_package_update(&mods, "audiotools"))
            .or_else(|| find_pypi_update(&["hunyuanvideo-foley"]))
    } else {
        None
    };
    let tangoflux_update = if check_updates && tangoflux_ok {
        check_git_package_update(&mods, "tangoflux").or_else(|| find_pypi_update(&["tangoflux"]))
    } else {
        None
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
            update_available: None,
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
            update_available: if torch_ok {
                find_pypi_update(&["torch", "torchaudio"])
            } else {
                None
            },
        },
        DependencyItem {
            id: Cow::Borrowed("diffusers"),
            name: Cow::Borrowed("Diffusers"),
            required: true,
            installed: diffusers_ok,
            detail: diffusers_det,
            tooltip: Cow::Borrowed(
                "Hugging Face diffusion pipeline library (FLUX.3, FLUX.2, FLUX.1/Kontext, Ideogram 4.6, Qwen-Image/Edit, Z-Image, SDXL, SD 3.5, SD 1.5, HiDream-I1, Wan 2.2, MiniMax-H3, LTX-2/LTX-Video, HunyuanVideo, CogVideoX).",
            ),
            update_available: diffusers_update,
        },
        DependencyItem {
            id: Cow::Borrowed("transformers"),
            name: Cow::Borrowed("Transformers"),
            required: true,
            installed: transformers_ok,
            detail: transformers_det,
            tooltip: Cow::Borrowed(
                "Text and Vision-Language encoders (Qwen3, Qwen3-VL, Qwen2.5-VL, UMT5-XXL) and MusicGen/Bark audio models.",
            ),
            update_available: if transformers_ok {
                find_pypi_update(&["transformers"])
            } else {
                None
            },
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
            update_available: if accel_ok {
                find_pypi_update(&["accelerate"])
            } else {
                None
            },
        },
        DependencyItem {
            id: Cow::Borrowed("peft"),
            name: Cow::Borrowed("PEFT (LoRA)"),
            required: true,
            installed: peft_ok,
            detail: peft_det,
            tooltip: Cow::Borrowed(
                "Required by Diffusers LoRA loading and built-in + LoRA training across FLUX.2-klein, FLUX.1, Z-Image, Qwen-Image, and SDXL.",
            ),
            update_available: if peft_ok {
                find_pypi_update(&["peft"])
            } else {
                None
            },
        },
        DependencyItem {
            id: Cow::Borrowed("huggingface_hub"),
            name: Cow::Borrowed("Hugging Face Hub"),
            required: true,
            installed: hf_hub_ok,
            detail: hf_hub_det,
            tooltip: Cow::Borrowed(
                "Model & LoRA snapshot download and caching client used by the Python worker.",
            ),
            update_available: if hf_hub_ok {
                find_pypi_update(&["huggingface-hub"])
            } else {
                None
            },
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
            update_available: if pil_ok {
                find_pypi_update(&["pillow"])
            } else {
                None
            },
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
                "Encodes video frame sequences to MP4 (via imageio + imageio-ffmpeg), performs lossless clip concatenation, and muxes video + audio.",
            ),
            update_available: if ffmpeg_ok && imageio_ok {
                find_pypi_update(&["imageio", "imageio-ffmpeg"])
            } else {
                None
            },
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
            update_available: if ftfy_ok {
                find_pypi_update(&["ftfy"])
            } else {
                None
            },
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
            update_available: if gguf_ok {
                find_pypi_update(&["gguf"])
            } else {
                None
            },
        },
        DependencyItem {
            id: Cow::Borrowed("opencv"),
            name: Cow::Borrowed("OpenCV (cv2)"),
            required: false,
            installed: cv2_ok,
            detail: cv2_det,
            tooltip: Cow::Borrowed(
                "Required by Ideogram 4.6 image preprocessing, YuNet face detection, optical-flow stabilization, and video frame utilities.",
            ),
            update_available: if cv2_ok {
                find_pypi_update(&["opencv-python-headless", "opencv-python"])
            } else {
                None
            },
        },
        DependencyItem {
            id: Cow::Borrowed("spandrel"),
            name: Cow::Borrowed("Spandrel (Video Upscale & Face Restore)"),
            required: false,
            installed: spandrel_ok,
            detail: if spandrel_ok {
                if spandrel_extra_ok {
                    format!("{spandrel_det} (+extra-arches)")
                } else {
                    spandrel_det
                }
            } else {
                spandrel_det
            },
            tooltip: Cow::Borrowed(
                "Pure-PyTorch loader for 40+ super-resolution & face restoration architectures (SPAN, Real-ESRGAN, UltraSharp, AnimeVideo v3, CodeFormer, GFPGAN) with zero basicsr/CUDA compilation.",
            ),
            update_available: if spandrel_ok {
                find_pypi_update(&["spandrel", "spandrel-extra-arches"])
            } else {
                None
            },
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
            update_available: if bnb_ok {
                find_pypi_update(&["bitsandbytes"])
            } else {
                None
            },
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
            update_available: None,
        },
        DependencyItem {
            id: Cow::Borrowed("audio_io"),
            name: Cow::Borrowed("Audio I/O (soundfile + scipy + librosa)"),
            required: false,
            installed: audio_io_ok,
            detail: audio_io_det,
            tooltip: Cow::Borrowed(
                "Required for audio generation adapters (Stable Audio Open, AudioLDM 2/MusicLDM, MusicGen, Bark), PyAV MiniMax-H3 refs, and WAV loading.",
            ),
            update_available: if audio_io_ok {
                find_pypi_update(&["soundfile", "scipy", "torchsde", "librosa", "av"])
            } else {
                None
            },
        },
        DependencyItem {
            id: Cow::Borrowed("mmaudio"),
            name: Cow::Borrowed("MMAudio (V2A Foley)"),
            required: false,
            installed: mmaudio_ok,
            detail: if mmaudio_ok || mmaudio_det.starts_with("error:") {
                mmaudio_det
            } else {
                "optional (installed via Install/Update button)".to_owned()
            },
            tooltip: Cow::Borrowed(
                "Optional Video-to-Audio Foley package for frame-synced sound generation (`hkchengrex/MMAudio`). Installed cleanly with `--no-deps` so NumPy/PyTorch versions stay intact.",
            ),
            update_available: mmaudio_update,
        },
        DependencyItem {
            id: Cow::Borrowed("hunyuan_foley"),
            name: Cow::Borrowed("HunyuanVideo-Foley (V2A)"),
            required: false,
            installed: hvf_ok,
            detail: if hvf_ok || hvf_det.starts_with("error:") {
                hvf_det
            } else {
                "optional (installed via Install/Update button)".to_owned()
            },
            tooltip: Cow::Borrowed(
                "Optional 48 kHz Video-to-Audio Foley package (`Tencent-Hunyuan/HunyuanVideo-Foley` + `descriptinc/audiotools`). Installed with `--no-deps` so modern Transformers/NumPy stay intact.",
            ),
            update_available: hvf_update,
        },
        DependencyItem {
            id: Cow::Borrowed("tangoflux"),
            name: Cow::Borrowed("TangoFlux (Flow Audio)"),
            required: false,
            installed: tangoflux_ok,
            detail: if tangoflux_ok || tangoflux_det.starts_with("error:") {
                tangoflux_det
            } else {
                "optional (installed via Install/Update button)".to_owned()
            },
            tooltip: Cow::Borrowed(
                "Optional 44.1 kHz rectified-flow text-to-audio package (`declare-lab/TangoFlux` + `datasets`). Installed with `--no-deps` so PyTorch/Diffusers versions stay intact.",
            ),
            update_available: tangoflux_update,
        },
    ];

    #[cfg(target_os = "macos")]
    let mut items = items;
    #[cfg(target_os = "macos")]
    {
        items.push(DependencyItem {
            id: Cow::Borrowed("mlx"),
            name: Cow::Borrowed("MLX (Apple Silicon Native)"),
            required: false,
            installed: mlx_ok,
            detail: if mlx_ok || mlx_det.starts_with("error:") {
                mlx_det
            } else {
                "optional (Apple Silicon native acceleration)".to_owned()
            },
            tooltip: Cow::Borrowed(
                "Apple's native unified-memory Metal array framework powering mflux, mlx-audio, and mlx-video on Apple Silicon Macs.",
            ),
            update_available: if mlx_ok {
                find_pypi_update(&["mlx"])
            } else {
                None
            },
        });
        items.push(DependencyItem {
            id: Cow::Borrowed("mflux"),
            name: Cow::Borrowed("mflux (MLX Image & SeedVR2)"),
            required: false,
            installed: mflux_ok,
            detail: if mflux_ok || mflux_det.starts_with("error:") {
                mflux_det
            } else {
                "optional (installed via Install/Update on Apple Silicon)".to_owned()
            },
            tooltip: Cow::Borrowed(
                "Native Apple Silicon MLX image & SeedVR2 upscaling engine for FLUX.3 Image Klein, FLUX.2-klein, FLUX.1, Qwen-Image/Edit, Z-Image-Turbo, and SeedVR2 with 4/8-bit quantization.",
            ),
            update_available: if mflux_ok {
                find_pypi_update(&["mflux"])
            } else {
                None
            },
        });
        items.push(DependencyItem {
            id: Cow::Borrowed("mlx_audio"),
            name: Cow::Borrowed("mlx-audio (MLX TTS & Audio)"),
            required: false,
            installed: mlx_audio_ok,
            detail: if mlx_audio_ok || mlx_audio_det.starts_with("error:") {
                mlx_audio_det
            } else {
                "optional (installed via Install/Update on Apple Silicon)".to_owned()
            },
            tooltip: Cow::Borrowed(
                "Native Apple Silicon MLX audio engine supporting Kokoro, Qwen3-TTS, Dia, Chatterbox, F5-TTS, Stable Audio, and MiniMax Music.",
            ),
            update_available: if mlx_audio_ok {
                find_pypi_update(&["mlx-audio"])
            } else {
                None
            },
        });
        items.push(DependencyItem {
            id: Cow::Borrowed("mlx_video"),
            name: Cow::Borrowed("mlx-video (MLX LTX-2 & Wan)"),
            required: false,
            installed: mlx_video_ok,
            detail: if mlx_video_ok || mlx_video_det.starts_with("error:") {
                mlx_video_det
            } else {
                "optional (installed via Install/Update on Apple Silicon)".to_owned()
            },
            tooltip: Cow::Borrowed(
                "Native Apple Silicon MLX video & synchronized audio-video engine for LTX-2 and Wan 2.1/2.2.",
            ),
            update_available: if mlx_video_ok {
                find_pypi_update(&["mlx-video-with-audio", "mlx-video"])
            } else {
                None
            },
        });
    }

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
            update_available: None,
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
    let resolved = resolve_executable_path(bin);
    let mut cmd = Command::new(resolved);
    configure_background_command(&mut cmd);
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
        let (line_tx, line_rx) = std::sync::mpsc::channel::<String>();
        let stdout_handle = std::thread::spawn(move || {
            for line in BufReader::new(out_pipe).lines().map_while(Result::ok) {
                if line_tx.send(line).is_err() {
                    break;
                }
            }
        });
        loop {
            if cancel.load(Ordering::Relaxed) {
                let _ = child.kill();
                let _ = child.wait();
                let _ = stdout_handle.join();
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }
                return Err("Installation cancelled by user".to_owned());
            }
            match line_rx.recv_timeout(std::time::Duration::from_millis(50)) {
                Ok(line) => {
                    if !line.trim().is_empty() {
                        on_line(line);
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        let _ = stdout_handle.join();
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
/// when installed alongside bleeding-edge 3.14, and supports the `py` launcher on Windows).
fn pick_bootstrap_python() -> (String, Vec<String>) {
    #[cfg(target_os = "windows")]
    {
        for args in [
            vec!["-3.12".to_owned()],
            vec!["-3.13".to_owned()],
            vec!["-3.11".to_owned()],
        ] {
            let arg_refs: Vec<&str> = args
                .iter()
                .map(String::as_str)
                .chain(["--version"])
                .collect();
            if command_version("py", &arg_refs).is_some() {
                return ("py".to_owned(), args);
            }
        }
        for cand in [
            "python3.12",
            "python3.13",
            "python3.11",
            "python",
            "python3",
        ] {
            if let Some(ver) = command_version(cand, &["--version"])
                && ver.to_ascii_lowercase().starts_with("python")
            {
                return (cand.to_owned(), Vec::new());
            }
        }
        ("python".to_owned(), Vec::new())
    }
    #[cfg(not(target_os = "windows"))]
    {
        for cand in [
            "python3.12",
            "python3.13",
            "python3.11",
            "python3",
            "python",
        ] {
            if command_version(cand, &["--version"]).is_some() {
                return (cand.to_owned(), Vec::new());
            }
        }
        ("python3".to_owned(), Vec::new())
    }
}

/// Captures installed `torch`/`torchvision`/`torchaudio` versions into a temporary pip
/// constraints file so subsequent PyPI installs cannot overwrite CUDA/ROCm wheels with CPU wheels.
fn write_torch_constraints_file(python_bin: &str) -> Option<PathBuf> {
    let script = r#"
import importlib.metadata as m
lines = []
for pkg in ("torch", "torchvision", "torchaudio"):
    try:
        lines.append(f"{pkg}=={m.version(pkg)}")
    except Exception:
        pass
print("\n".join(lines))
"#;
    let mut cmd = Command::new(python_bin);
    cmd.args(["-c", script]);
    let out = run_command_with_timeout(&mut cmd, std::time::Duration::from_secs(15))?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if text.is_empty() {
        return None;
    }
    let path = std::env::temp_dir().join(format!(
        "ligma-torch-constraints-{}.txt",
        std::process::id()
    ));
    std::fs::write(&path, format!("{text}\n")).ok()?;
    Some(path)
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
    let total_steps = 8usize;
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
            let (boot_py, boot_prefix) = pick_bootstrap_python();
            let venv_dir = default_venv_dir();
            if let Some(parent) = venv_dir.parent()
                && !parent.as_os_str().is_empty()
            {
                let _ = std::fs::create_dir_all(parent);
            }
            let venv_str = venv_dir.to_string_lossy().into_owned();
            let mut venv_args: Vec<&str> = boot_prefix.iter().map(String::as_str).collect();
            venv_args.extend(["-m", "venv", &venv_str]);
            if let Err(err) = run_streaming_step(&boot_py, &venv_args, cancel, &mut |line| {
                on_event(DepInstallEvent::LogLine(line))
            }) {
                let fallback = venv_python_path(&venv_dir).to_string_lossy().into_owned();
                let report = check_dependencies(&fallback);
                on_event(DepInstallEvent::Finished {
                    report,
                    ok: false,
                    summary: format!("Failed to create .venv at {venv_str}: {err}"),
                });
                return;
            }
            match find_venv_python() {
                Some(p) => p,
                None => {
                    let fallback = venv_python_path(&venv_dir).to_string_lossy().into_owned();
                    let report = check_dependencies(&fallback);
                    on_event(DepInstallEvent::Finished {
                        report,
                        ok: false,
                        summary: format!(
                            ".venv created at {venv_str} but python executable was not found"
                        ),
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
        GpuBackend::Cuda => {
            if cfg!(target_os = "windows") {
                // On Windows, default PyPI only ships CPU-only torch wheels; use PyTorch CUDA index.
                vec![
                    "-m",
                    "pip",
                    "install",
                    "--upgrade",
                    "--index-url",
                    "https://download.pytorch.org/whl/cu126",
                    "torch",
                    "torchvision",
                    "torchaudio",
                ]
            } else {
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
        }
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

    // Freeze exact installed torch/torchvision/torchaudio versions so subsequent PyPI installs
    // cannot silently overwrite CUDA/ROCm PyTorch wheels with CPU-only wheels.
    let constraints_path = write_torch_constraints_file(&py);
    let constraints_str = constraints_path
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned());
    struct ConstraintsGuard(Option<PathBuf>);
    impl Drop for ConstraintsGuard {
        fn drop(&mut self) {
            if let Some(p) = self.0.take() {
                let _ = std::fs::remove_file(p);
            }
        }
    }
    let _constraints_guard = ConstraintsGuard(constraints_path.clone());
    let with_constraints = |base: &[&str]| -> Vec<String> {
        let mut args: Vec<String> = base.iter().map(|s| (*s).to_owned()).collect();
        if let Some(c) = &constraints_str
            && args.len() >= 3
            && args[1] == "pip"
            && args[2] == "install"
            && !args.iter().any(|a| a == "--no-deps")
        {
            args.push("-c".to_owned());
            args.push(c.clone());
        }
        args
    };

    // On Apple Silicon macOS, install optional MLX packages BEFORE upgrading `transformers`
    // and `diffusers` from git HEAD so any upper pin in MLX packages cannot downgrade them.
    let mut optional_warnings: Vec<&'static str> = Vec::new();
    #[cfg(target_os = "macos")]
    if hw.backend == GpuBackend::Mps {
        emit_progress(
            4,
            "Installing/updating optional Apple Silicon MLX stack (mlx, mflux, mlx-audio, mlx-video)...",
            &mut on_event,
        );
        for (label, pkg) in [
            ("MLX", "mlx"),
            ("mflux", "mflux"),
            ("mlx-audio", "mlx-audio"),
            ("mlx-video", "mlx-video-with-audio"),
        ] {
            if cancel.load(Ordering::Relaxed) {
                let report = check_dependencies(&py);
                on_event(DepInstallEvent::Finished {
                    report,
                    ok: false,
                    summary: "Installation cancelled by user.".to_owned(),
                });
                return;
            }
            let owned = with_constraints(&["-m", "pip", "install", "--upgrade", pkg]);
            let refs: Vec<&str> = owned.iter().map(String::as_str).collect();
            if let Err(err) = run_streaming_step(&py, &refs, cancel, &mut |line| {
                on_event(DepInstallEvent::LogLine(line))
            }) {
                on_event(DepInstallEvent::LogLine(format!(
                    "Warning: optional Apple Silicon {label} install failed ({err}); continuing..."
                )));
                optional_warnings.push(label);
            }
        }
    }

    // Step 4: Install / upgrade core diffusion, vision, GGUF, audio, and video/FFmpeg packages.
    emit_progress(
        4,
        "Installing/updating diffusers, transformers, accelerate, GGUF, OpenCV, audio I/O, and imageio-ffmpeg...",
        &mut on_event,
    );
    let mut pkg_args = vec![
        "-m",
        "pip",
        "install",
        "--upgrade",
        "transformers",
        "accelerate",
        "pillow",
        "gguf",
        "opencv-python-headless",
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
        "librosa",
        "av",
        "einops",
        "pyyaml",
        "tiktoken",
        "spandrel",
        "spandrel-extra-arches",
    ];
    if hw.backend == GpuBackend::Cuda && (cfg!(target_os = "linux") || cfg!(target_os = "windows"))
    {
        pkg_args.push("bitsandbytes");
    }
    let constrained_pkg_args = with_constraints(&pkg_args);
    let pkg_arg_refs: Vec<&str> = constrained_pkg_args.iter().map(String::as_str).collect();
    if let Err(err) = run_streaming_step(&py, &pkg_arg_refs, cancel, &mut |line| {
        on_event(DepInstallEvent::LogLine(line))
    }) {
        let report = check_dependencies(&py);
        on_event(DepInstallEvent::Finished {
            report,
            ok: false,
            summary: format!("Runtime packages install/update failed: {err}"),
        });
        return;
    }

    // Force-upgrade `diffusers` from git HEAD (`--force-reinstall --no-deps` guarantees pip
    // actually pulls newer upstream commits even when the `.dev0` version string is unchanged).
    let diffusers_already = probe_python_modules(&py)
        .get("diffusers")
        .and_then(|v| v.as_str())
        .is_some_and(|s| !s.starts_with("error:"));
    let diffusers_args: Vec<&str> = if diffusers_already {
        vec![
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--force-reinstall",
            "--no-deps",
            "git+https://github.com/huggingface/diffusers.git",
        ]
    } else {
        vec![
            "-m",
            "pip",
            "install",
            "--upgrade",
            "git+https://github.com/huggingface/diffusers.git",
        ]
    };
    if let Err(err) = run_streaming_step(&py, &diffusers_args, cancel, &mut |line| {
        on_event(DepInstallEvent::LogLine(line))
    }) {
        let report = check_dependencies(&py);
        on_event(DepInstallEvent::Finished {
            report,
            ok: false,
            summary: format!("Diffusers git install/update failed: {err}"),
        });
        return;
    }

    // Step 5: Install / upgrade optional V2A Foley package (`MMAudio`) cleanly using `--no-deps`
    // alongside its safe runtime libraries so `MMAudio`'s older `numpy<2.1` / `torchcodec` pins
    // cannot downgrade or break modern Python/NumPy/PyTorch environments.
    emit_progress(
        5,
        "Installing/updating optional MMAudio (V2A Foley)...",
        &mut on_event,
    );
    let mut handle_optional = |step: usize,
                               progress_msg: &str,
                               label: &'static str,
                               deps: &[&str],
                               git_args: &[&str]|
     -> bool {
        emit_progress(step, progress_msg, &mut on_event);
        if cancel.load(Ordering::Relaxed) {
            let report = check_dependencies(&py);
            on_event(DepInstallEvent::Finished {
                report,
                ok: false,
                summary: "Installation cancelled by user.".to_owned(),
            });
            return false;
        }
        let constrained_deps = with_constraints(deps);
        let dep_refs: Vec<&str> = constrained_deps.iter().map(String::as_str).collect();
        if let Err(err) = run_streaming_step(&py, &dep_refs, cancel, &mut |line| {
            on_event(DepInstallEvent::LogLine(line))
        }) {
            if cancel.load(Ordering::Relaxed) {
                let report = check_dependencies(&py);
                on_event(DepInstallEvent::Finished {
                    report,
                    ok: false,
                    summary: "Installation cancelled by user.".to_owned(),
                });
                return false;
            }
            on_event(DepInstallEvent::LogLine(format!(
                "Warning: optional {label} runtime deps failed ({err}); continuing..."
            )));
            optional_warnings.push(label);
            return true;
        }
        if let Err(err) = run_streaming_step(&py, git_args, cancel, &mut |line| {
            on_event(DepInstallEvent::LogLine(line))
        }) {
            if cancel.load(Ordering::Relaxed) {
                let report = check_dependencies(&py);
                on_event(DepInstallEvent::Finished {
                    report,
                    ok: false,
                    summary: "Installation cancelled by user.".to_owned(),
                });
                return false;
            }
            on_event(DepInstallEvent::LogLine(format!(
                "Warning: optional {label} git install failed ({err}); continuing..."
            )));
            optional_warnings.push(label);
        }
        true
    };
    let mmaudio_runtime_deps = [
        "-m",
        "pip",
        "install",
        "--upgrade",
        "colorlog",
        "omegaconf",
        "open-clip-torch",
        "timm",
        "torchdiffeq",
        "tensordict",
        "python-dotenv",
        "gitpython",
    ];
    if !handle_optional(
        5,
        "Installing/updating optional MMAudio (V2A Foley)...",
        "MMAudio",
        &mmaudio_runtime_deps,
        &[
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--force-reinstall",
            "--no-deps",
            "git+https://github.com/hkchengrex/MMAudio.git",
        ],
    ) {
        return;
    }

    // Step 6: Install / upgrade optional HunyuanVideo-Foley (`hunyuanvideo_foley` + `audiotools`)
    // cleanly using `--no-deps` alongside its safe runtime deps so its legacy `numpy==1.26.4`,
    // `transformers@v4.49.0-SigLIP-2`, `gradio==3.50.2`, and `protobuf<5` pins cannot downgrade
    // modern Transformers/NumPy/Protobuf.
    let hvf_runtime_deps = [
        "-m",
        "pip",
        "install",
        "--upgrade",
        "loguru",
        "easydict",
        "omegaconf",
        "timm",
        "pandas",
        "pyarrow",
        "argbind",
        "pyloudnorm",
        "importlib-resources",
        "julius",
        "ffmpy",
        "pystoi",
        "torch-stoi",
        "flatten-dict",
        "randomname",
    ];
    if !handle_optional(
        6,
        "Installing/updating optional HunyuanVideo-Foley (V2A)...",
        "HunyuanVideo-Foley",
        &hvf_runtime_deps,
        &[
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--force-reinstall",
            "--no-deps",
            "git+https://github.com/descriptinc/audiotools.git",
            "git+https://github.com/Tencent-Hunyuan/HunyuanVideo-Foley.git",
        ],
    ) {
        return;
    }

    // Step 7: Install / upgrade optional TangoFlux (`declare-lab/TangoFlux`) cleanly with
    // `--no-deps` + `datasets` so its pinned `torch==2.4.0` / `diffusers==0.30.0` /
    // `transformers==4.44.0` cannot downgrade the environment.
    if !handle_optional(
        7,
        "Installing/updating optional TangoFlux (Flow Audio)...",
        "TangoFlux",
        &["-m", "pip", "install", "--upgrade", "datasets"],
        &[
            "-m",
            "pip",
            "install",
            "--upgrade",
            "--force-reinstall",
            "--no-deps",
            "git+https://github.com/declare-lab/TangoFlux.git",
        ],
    ) {
        return;
    }

    // Step 8: Ensure Homebrew ffmpeg is present on macOS & run final verification.
    #[cfg(target_os = "macos")]
    {
        emit_progress(
            8,
            "Verifying installed dependencies & FFmpeg...",
            &mut on_event,
        );
        if command_version("ffmpeg", &["-version"]).is_none()
            && command_version("brew", &["--version"]).is_some()
        {
            let _ = run_streaming_step("brew", &["install", "ffmpeg"], cancel, &mut |line| {
                on_event(DepInstallEvent::LogLine(line))
            });
        }
    }
    #[cfg(not(target_os = "macos"))]
    emit_progress(8, "Verifying installed dependencies...", &mut on_event);

    let report = check_dependencies(&py);
    let missing_count = report.missing_required().len();
    let (ok, summary) = if missing_count == 0 {
        if optional_warnings.is_empty() {
            (
                true,
                "All Python, PyTorch, Diffusers, Audio/Foley (MMAudio, HunyuanVideo-Foley, TangoFlux), and FFmpeg dependencies are installed & up to date!"
                    .to_owned(),
            )
        } else {
            (
                true,
                format!(
                    "Required dependencies installed/updated (optional warning for {}; see log).",
                    optional_warnings.join(", ")
                ),
            )
        }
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
                    update_available: None,
                },
                DependencyItem {
                    id: Cow::Borrowed("llama_server"),
                    name: Cow::Borrowed("llama-server"),
                    required: false,
                    installed: false,
                    detail: "not installed".to_owned(),
                    tooltip: Cow::Borrowed(""),
                    update_available: None,
                },
            ],
        };
        assert!(report.has_missing_required());
        let (badge, tip) = report.title_bar_warning().unwrap();
        assert!(badge.contains("PyTorch"));
        assert!(tip.contains("Settings"));
    }

    #[test]
    fn parses_pip_outdated_and_git_ls_remote_and_counts_updates() {
        let pip_json = r#"[
            {"name": "transformers", "version": "5.27.1", "latest_version": "5.28.0"},
            {"name": "opencv_python", "version": "4.10.0", "latest_version": "4.11.0"}
        ]"#;
        let map = parse_pip_outdated_json(pip_json);
        assert_eq!(map.get("transformers").map(String::as_str), Some("5.28.0"));
        assert_eq!(map.get("opencv-python").map(String::as_str), Some("4.11.0"));

        let ls_out = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678\tHEAD\n";
        assert_eq!(
            parse_git_ls_remote_head(ls_out).as_deref(),
            Some("a1b2c3d4e5f60718293a4b5c6d7e8f9012345678")
        );
        assert_eq!(parse_git_ls_remote_head("not-a-sha\tHEAD"), None);

        let report = DependencyReport {
            checked: true,
            venv_exists: true,
            python_bin_used: ".venv/bin/python".to_owned(),
            items: vec![
                DependencyItem {
                    id: Cow::Borrowed("transformers"),
                    name: Cow::Borrowed("Transformers"),
                    required: true,
                    installed: true,
                    detail: "5.27.1".to_owned(),
                    tooltip: Cow::Borrowed(""),
                    update_available: Some("5.28.0".to_owned()),
                },
                DependencyItem {
                    id: Cow::Borrowed("mmaudio"),
                    name: Cow::Borrowed("MMAudio (V2A Foley)"),
                    required: false,
                    installed: false,
                    detail: "optional".to_owned(),
                    tooltip: Cow::Borrowed(""),
                    update_available: None,
                },
            ],
        };
        assert_eq!(report.outdated_count(), 1);
        assert!(report.has_missing_optional_python());

        for opt_id in ["hunyuan_foley", "tangoflux"] {
            let opt_report = DependencyReport {
                checked: true,
                venv_exists: true,
                python_bin_used: ".venv/bin/python".to_owned(),
                items: vec![DependencyItem {
                    id: Cow::Borrowed(opt_id),
                    name: Cow::Borrowed(opt_id),
                    required: false,
                    installed: false,
                    detail: "optional".to_owned(),
                    tooltip: Cow::Borrowed(""),
                    update_available: None,
                }],
            };
            assert!(
                opt_report.has_missing_optional_python(),
                "missing optional `{opt_id}` should trigger install prompt"
            );
        }
    }

    #[test]
    fn probe_python_modules_avoids_eager_mlx_imports() {
        assert!(PYTHON_PROBE_SCRIPT.contains("mlx_meta_dists"));
        assert!(PYTHON_PROBE_SCRIPT.contains("importlib.util.find_spec(\"mlx.core\")"));
        assert!(PYTHON_PROBE_SCRIPT.contains("importlib.metadata.version(dist_name)"));
        if let Some(venv_py) = find_venv_python() {
            let py = venv_py.display().to_string();
            let mods = probe_python_modules(&py);
            assert!(
                !mods.is_empty(),
                "probe_python_modules returned empty map for {py}"
            );
            if let Some(mlx_val) = mods.get("mlx").and_then(|v| v.as_str()) {
                assert!(
                    !mlx_val.starts_with("error:"),
                    "unexpected mlx probe error: {mlx_val}"
                );
                assert_ne!(
                    mlx_val, "installed",
                    "mlx probe should report package metadata version"
                );
            }
        }
    }
}
