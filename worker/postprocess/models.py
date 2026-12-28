"""Curated Hugging Face weight catalog, safe cache resolution, and Spandrel model loader."""

from __future__ import annotations

import os
import zipfile
from pathlib import Path
from typing import Any, Callable

# Each curated key lists `(repo_id, filename)` mirrors tried in order.
CURATED_WEIGHT_MIRRORS: dict[str, list[tuple[str, str]]] = {
    # Realistic super-resolution (Spandrel)
    "span_clear_reality": [
        ("skbhadra/ClearRealityV1", "4x-ClearRealityV1.pth"),
        ("Kim2091/ClearRealityV1", "4x-ClearRealityV1.pth"),
    ],
    "real_esrgan_x2plus": [
        ("ai-forever/Real-ESRGAN", "RealESRGAN_x2.pth"),
    ],
    "real_esrgan_x4plus": [
        ("ai-forever/Real-ESRGAN", "RealESRGAN_x4.pth"),
        ("polypo/RealESRGAN_x4_safetensors", "RealESRGAN_x4plus.safetensors"),
    ],
    "ultra_sharp_4x": [
        ("Kim2091/UltraSharp", "4x-UltraSharp.pth"),
        ("Kim2091/UltraSharp", "4x-UltraSharp.safetensors"),
    ],
    "nomos_8k_sc_4x": [
        ("Phips/4xNomos8kSC", "4xNomos8kSC.pth"),
        ("tomjackson2023/upscale_models", "4xNomos8kSC.pth"),
    ],
    # Animated / 2D super-resolution (Spandrel)
    "real_esrgan_anime_video_v3": [
        ("nateraw/real-esrgan", "realesr-animevideov3.pth"),
    ],
    "real_esrgan_anime_6b": [
        ("amd/realesrgan-x4plus-anime-6b", "RealESRGAN_x4plus_anime_6B.pth"),
        ("easygoing0114/AI_upscalers", "RealESRGAN_x4plus_anime_6B.pth"),
    ],
    # Face restoration (Spandrel) + YuNet 5-point detector (OpenCV DNN)
    "codeformer": [
        ("martintomov/comfy", "facerestore_models/codeformer.pth"),
        ("Gourieff/ReActor", "models/facerestore_models/codeformer-v0.1.0.pth"),
    ],
    "gfpgan_v14": [
        ("martintomov/comfy", "facerestore_models/GFPGANv1.4.pth"),
        ("Gourieff/ReActor", "models/facerestore_models/GFPGANv1.4.pth"),
    ],
    "yunet": [
        ("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx"),
    ],
    "sface": [
        ("opencv/face_recognition_sface", "face_recognition_sface_2021dec.onnx"),
    ],
    "arcface_r50": [
        ("public-data/insightface", "models/buffalo_l/w600k_r50.onnx"),
        ("MonsterMMORPG/tools", "w600k_r50.onnx"),
    ],
    # RIFE v4.x optical flow weights
    "rife_425": [
        ("anon0077/RIFE-Models", "RIFE_v4.25.zip"),
        ("gpanaretou/practical-rife-interpolation", "train_log/flownet.pkl"),
    ],
    "rife_426": [
        ("anon0077/RIFE-Models", "RIFE_v4.26.zip"),
    ],
    "rife_422_lite": [
        ("anon0077/RIFE-Models", "RIFE_v4.22_lite.zip"),
    ],
}

DIFFUSION_VSR_DEFAULT_REPOS: dict[str, str] = {
    "seed_vr2": "ByteDance-Seed/SeedVR2-3B",
    "flash_vsr": "JunhaoZhuang/FlashVSR-v1.1",
}

# Legacy serde `snake_case` variants emitted by older clients before explicit `#[serde(rename)]`.
LEGACY_KEY_ALIASES: dict[str, str] = {
    "real_esrgan_x2_plus": "real_esrgan_x2plus",
    "real_esrgan_x4_plus": "real_esrgan_x4plus",
    "ultra_sharp4x": "ultra_sharp_4x",
    "nomos8k_sc4x": "nomos_8k_sc_4x",
    "real_esrgan_anime6_b": "real_esrgan_anime_6b",
    "code_former": "codeformer",
    "rife425": "rife_425",
    "rife426": "rife_426",
    "rife422_lite": "rife_422_lite",
    "strong_denoise_nl_means": "strong_denoise_nlmeans",
    "fine35mm": "fine_35mm",
    "heavy16mm": "heavy_16mm",
    "pro_res422_hq": "prores_422_hq",
}


def normalize_post_process_key(raw: Any, default: str = "") -> str:
    """Normalizes a post-processing enum/model key to its canonical lowercase identifier."""
    val = str(raw if raw is not None else default).strip().lower()
    if not val:
        val = default
    return LEGACY_KEY_ALIASES.get(val, val)

_WEIGHT_EXTS = (".safetensors", ".pth", ".pt", ".ckpt", ".bin", ".pkl", ".onnx")


def _hf_hub_dir() -> Path:
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return Path(hf_home) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _find_cached_snapshot_file(repo_id: str, filename: str | None = None) -> Path | None:
    snap_root = _hf_hub_dir() / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if not snap_root.is_dir():
        return None
    snaps = sorted(
        (p for p in snap_root.iterdir() if p.is_dir()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for snap in snaps:
        if filename:
            exact = snap / filename
            if exact.is_file():
                return exact
        else:
            candidates = [
                p
                for p in sorted(snap.rglob("*"))
                if p.is_file() and p.suffix.lower() in _WEIGHT_EXTS
            ]
            if candidates:
                candidates.sort(key=lambda p: (0 if p.suffix.lower() == ".safetensors" else 1, p.name.lower()))
                return candidates[0]
    return None


def _extract_rife_zip_if_needed(path: Path) -> Path:
    """If `path` is a downloaded Practical-RIFE `.zip`, safely extracts its weight file next to it."""
    if path.suffix.lower() != ".zip":
        return path
    extract_dir = path.parent / f".extracted_{path.stem}"
    if extract_dir.is_dir():
        for existing_name in ("flownet.pkl",):
            cand = extract_dir / existing_name
            if cand.is_file():
                return cand
        for cand in sorted(extract_dir.iterdir()):
            if cand.is_file() and cand.suffix.lower() in (".safetensors", ".pth", ".pkl"):
                return cand
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "r") as zf:
        member = None
        for name in zf.namelist():
            low = name.lower()
            if low.endswith("flownet.pkl") or low.endswith(".safetensors") or low.endswith(".pth"):
                if ".." not in Path(name).parts:
                    member = name
                    break
        if member is None:
            raise RuntimeError(f"RIFE archive `{path.name}` did not contain flownet.pkl weights")
        out_name = "flownet.pkl" if member.lower().endswith(".pkl") else Path(member).name
        dest = extract_dir / out_name
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
        try:
            with zf.open(member, "r") as src, tmp.open("wb") as dst:
                dst.write(src.read())
            os.replace(tmp, dest)
        except Exception:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            raise
        return dest


def resolve_safe_project_file(project_root: Path, rel_path: str) -> Path:
    """Resolves a strictly project-relative file path without allowing traversal outside `project_root`."""
    cleaned = rel_path.strip()
    if not cleaned or "\x00" in cleaned or "\\" in cleaned:
        raise ValueError(f"unsafe relative file path: `{rel_path}`")
    p = Path(cleaned)
    if p.is_absolute() or any(part == ".." for part in p.parts):
        raise ValueError(f"path escapes project root: `{rel_path}`")
    resolved = (project_root / p).resolve()
    root_resolved = project_root.resolve()
    try:
        resolved.relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"path escapes project root: `{rel_path}`") from exc
    return resolved


def resolve_weight_file(
    key: str,
    *,
    custom_repo_or_path: str | None = None,
    project_root: Path | None = None,
    on_status: Callable[[str], None] | None = None,
) -> Path:
    """Resolves a curated or custom post-processing checkpoint to a local file path.

    Checks project-relative files (for custom weights), local HF hub cache, and falls back
    to `huggingface_hub.hf_hub_download` (auto-downloading tiny post-process checkpoints cleanly).
    """
    if custom_repo_or_path and custom_repo_or_path.strip():
        raw = custom_repo_or_path.strip()
        if project_root is not None:
            try:
                cand = resolve_safe_project_file(project_root, raw)
                if cand.is_file():
                    return _extract_rife_zip_if_needed(cand)
            except ValueError:
                pass
        # Treat as Hugging Face repo ID (e.g. `Kim2091/UltraSharp`) or `org/repo:filename`
        repo_id, explicit_file = (raw.split(":", 1) if ":" in raw else (raw, None))
        cached = _find_cached_snapshot_file(repo_id.strip(), explicit_file)
        if cached is not None:
            return _extract_rife_zip_if_needed(cached)
        if on_status:
            on_status(f"Downloading custom post-process model `{repo_id.strip()}`...")
        from huggingface_hub import HfApi, hf_hub_download

        target_file = explicit_file
        if not target_file:
            files = HfApi().list_repo_files(repo_id=repo_id.strip())
            weight_files = [f for f in files if Path(f).suffix.lower() in _WEIGHT_EXTS]
            if not weight_files:
                raise FileNotFoundError(
                    f"No compatible weight file ({', '.join(_WEIGHT_EXTS)}) found in `{repo_id}`"
                )
            weight_files.sort(key=lambda f: (0 if f.lower().endswith(".safetensors") else 1, f.lower()))
            target_file = weight_files[0]
        downloaded = Path(hf_hub_download(repo_id=repo_id.strip(), filename=target_file))
        return _extract_rife_zip_if_needed(downloaded)

    canonical_key = normalize_post_process_key(key)
    mirrors = CURATED_WEIGHT_MIRRORS.get(canonical_key)
    if not mirrors:
        raise ValueError(f"Unknown curated post-processing model key: `{key}`")

    # 1. Check local cache across all mirrors first (zero network when cached).
    for repo_id, filename in mirrors:
        cached = _find_cached_snapshot_file(repo_id, filename)
        if cached is not None:
            return _extract_rife_zip_if_needed(cached)

    # 2. Auto-download from the first working mirror via `huggingface_hub`.
    from huggingface_hub import hf_hub_download

    last_err: Exception | None = None
    for repo_id, filename in mirrors:
        try:
            if on_status:
                on_status(f"Downloading {canonical_key} weights ({repo_id}/{Path(filename).name})...")
            downloaded = Path(hf_hub_download(repo_id=repo_id, filename=filename))
            return _extract_rife_zip_if_needed(downloaded)
        except Exception as exc:
            last_err = exc
            continue
    raise RuntimeError(
        f"Failed to download post-processing weights for `{canonical_key}`: {last_err}"
    ) from last_err


def load_spandrel_model(weight_path: Path, device: str, half_precision: bool = True) -> tuple[Any, Any]:
    """Loads any Spandrel-compatible SR or face restoration checkpoint cleanly without `basicsr`.
    Returns `(model_descriptor, effective_torch_dtype)`."""
    import torch

    try:
        import spandrel
    except ImportError as exc:
        raise ModuleNotFoundError(
            "spandrel is required for neural upscaling and face restoration. "
            "Open Settings -> Runtime Dependencies and click Install/Update."
        ) from exc

    # PyTorch 2.16+ removed `torch.jit.script`, which `spandrel_extra_arches` uses as a
    # decorator on `CodeFormer`'s `swish()` helper. Install a transparent no-op shim before
    # importing so CodeFormer and all extra architectures register cleanly.
    if hasattr(torch, "jit") and not hasattr(torch.jit, "script"):
        def _compat_jit_script(obj: Any, *_args: Any, **_kwargs: Any) -> Any:
            return obj

        torch.jit.script = _compat_jit_script  # type: ignore[attr-defined]

    try:
        import spandrel_extra_arches

        spandrel_extra_arches.install(ignore_duplicates=True)
    except ModuleNotFoundError:
        # Optional extra architectures package isn't installed
        pass

    loader = spandrel.ModelLoader(device=torch.device("cpu"))
    try:
        desc = loader.load_from_file(str(weight_path))
    except spandrel.UnsupportedModelError as exc:
        raise RuntimeError(
            f"Spandrel could not recognize model architecture for `{weight_path.name}`. "
            "Ensure `spandrel-extra-arches` is installed (Settings -> Runtime Dependencies) "
            "and the checkpoint is a supported Spandrel SR or face-restoration weight."
        ) from exc
    if not isinstance(desc, spandrel.ImageModelDescriptor):
        raise RuntimeError(f"Weight `{weight_path.name}` is not a supported Spandrel image model")

    # Avoid Metal FP16 overflow artifacts in Conv/RRDB/CodeFormer layers on Apple Silicon MPS.
    use_half = (
        half_precision
        and device not in ("cpu", "mps")
        and getattr(desc, "supports_half", False)
    )
    dtype = torch.float16 if use_half else torch.float32
    desc = desc.to(torch.device(device))
    if use_half:
        try:
            desc.model.half()
        except Exception:
            dtype = torch.float32
            desc.model.float()
    else:
        desc.model.float()
    desc.eval()
    return desc, dtype
