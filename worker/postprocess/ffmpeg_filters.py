"""Pure, composable FFmpeg filtergraph & encoder command builders for Video Post-Processing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .models import normalize_post_process_key, resolve_safe_project_file


def _escape_ffmpeg_filter_path(path: Path) -> str:
    """Escapes a file path for FFmpeg filter options like `lut3d=file='...'`.
    FFmpeg applies two escaping passes (filtergraph parser + option parser):
    inside outer single quotes, `:` -> `\\:` and `'` -> `'\\\\\\''` survive both passes."""
    posix = path.resolve().as_posix()
    return (
        posix.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "'\\\\\\''")
    )


def build_pre_cleanup_filters(cleanup_cfg: dict[str, Any]) -> list[str]:
    """Builds Stage 0 pre-upscale temporal deflicker / denoising FFmpeg filters."""
    mode = normalize_post_process_key(cleanup_cfg.get("mode"), "off")
    strength = max(0.0, min(1.0, float(cleanup_cfg.get("strength", 0.5))))
    if mode == "off" or strength <= 0.001:
        return []

    if mode == "subtle_deflicker":
        size = max(3, int(round(3 + strength * 6)))
        s_val = 0.02 + strength * 0.04
        return [
            f"deflicker=mode=pm:size={size}",
            f"atadenoise=0a={s_val:.3f}:0b={s_val * 2:.3f}:1a={s_val:.3f}:1b={s_val * 2:.3f}:s=5",
        ]
    if mode == "temporal_denoise_hq":
        luma_s = 1.5 + strength * 3.5
        chroma_s = luma_s * 0.75
        luma_t = 3.0 + strength * 5.0
        chroma_t = luma_t * 0.75
        s_val = 0.03 + strength * 0.05
        return [
            f"atadenoise=0a={s_val:.3f}:0b={s_val * 2:.3f}:s=7",
            f"hqdn3d={luma_s:.2f}:{chroma_s:.2f}:{luma_t:.2f}:{chroma_t:.2f}",
        ]
    if mode == "strong_denoise_nlmeans":
        s_param = 2.0 + strength * 6.0
        return [f"nlmeans=s={s_param:.2f}:p=5:r=9"]
    if mode == "anime_clean":
        luma_s = 1.0 + strength * 2.0
        chroma_s = 1.5 + strength * 2.5
        luma_t = 2.0 + strength * 3.0
        return [f"hqdn3d={luma_s:.2f}:{chroma_s:.2f}:{luma_t:.2f}:{luma_t * 0.8:.2f}"]
    return []


def build_classical_upscale_filters(
    upscale_cfg: dict[str, Any], target_w: int, target_h: int
) -> list[str]:
    """Builds Stage 1 classical FFmpeg scaling filters (`lanczos`, `spline36`, `fsr_style_cas`)."""
    if not upscale_cfg.get("enabled", False):
        return []
    engine = str(upscale_cfg.get("engine", "lanczos")).lower()
    if engine == "spline36":
        return [f"scale={target_w}:{target_h}:flags=spline"]
    if engine == "fsr_style_cas":
        return [f"scale={target_w}:{target_h}:flags=lanczos", "cas=strength=0.35"]
    if engine == "lanczos":
        return [f"scale={target_w}:{target_h}:flags=lanczos"]
    return []


def build_ffmpeg_vfi_filters(interp_cfg: dict[str, Any], src_fps: float) -> tuple[list[str], float]:
    """Builds FFmpeg-only frame interpolation and/or speed-change filters.
    Returns `(filter_list, effective_output_fps)`."""
    engine = str(interp_cfg.get("engine", "off")).lower()
    speed = max(0.25, min(2.0, float(interp_cfg.get("speed_factor", 1.0))))
    rate_mode = str(interp_cfg.get("rate_mode", "target_fps")).lower()
    mult = max(1, int(interp_cfg.get("multiplier", 2)))
    target_fps = max(8.0, float(interp_cfg.get("target_fps", 48)))

    filters: list[str] = []
    if abs(speed - 1.0) > 0.01:
        pts_mult = 1.0 / speed
        filters.append(f"setpts={pts_mult:.4f}*PTS")

    out_fps = float(src_fps)
    if engine in ("ffmpeg_mci", "ffmpeg_blend"):
        if rate_mode == "multiplier":
            out_fps = max(8.0, float(src_fps) * float(mult) * speed)
            # When slowing down (e.g. 0.5× + 2× mult), keep smooth native FPS instead of doubling twice
            if speed < 0.99:
                out_fps = max(float(src_fps), float(src_fps) * float(mult) * speed)
        else:
            out_fps = target_fps
        if engine == "ffmpeg_mci":
            filters.append(
                f"minterpolate=fps={out_fps:.3f}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
            )
        else:
            filters.append(f"minterpolate=fps={out_fps:.3f}:mi_mode=blend")
    return filters, out_fps


def build_polish_filters(polish_cfg: dict[str, Any], project_root: Path | None = None) -> list[str]:
    """Builds Stage 4 single-pass FFmpeg look, deband, sharpening, color/LUT, and film grain filters."""
    filters: list[str] = []

    # 1. Debanding
    deband = str(polish_cfg.get("deband", "off")).lower()
    if deband == "subtle":
        filters.append("deband=1thr=0.015:2thr=0.015:3thr=0.015:range=16:blur=1")
    elif deband == "medium":
        filters.append("deband=1thr=0.03:2thr=0.03:3thr=0.03:range=20:blur=1")
    elif deband == "strong":
        filters.append("deband=1thr=0.06:2thr=0.06:3thr=0.06:range=24:blur=1")

    # 2. Adaptive Sharpening
    sh_mode = str(polish_cfg.get("sharpen_mode", "off")).lower()
    sh_str = max(0.0, min(1.0, float(polish_cfg.get("sharpen_strength", 0.25))))
    if sh_mode == "cas" and sh_str > 0.005:
        filters.append(f"cas=strength={sh_str:.3f}")
    elif sh_mode == "unsharp" and sh_str > 0.005:
        amt = 0.2 + sh_str * 1.4
        filters.append(f"unsharp=5:5:{amt:.3f}:5:5:0.0")

    # 3. Built-in Color Look Preset
    preset = str(polish_cfg.get("color_preset", "none")).lower()
    if preset == "cinematic_teal_orange":
        filters.append("colorbalance=rs=-0.06:gs=-0.01:bs=0.07:rm=0.03:gm=0.00:bm=-0.03:rh=0.06:gh=0.02:bh=-0.06")
        filters.append("eq=contrast=1.08:saturation=1.06")
    elif preset == "warm_film":
        filters.append("colorbalance=rs=0.05:gs=0.02:bs=-0.05:rh=0.07:gh=0.03:bh=-0.06")
        filters.append("eq=contrast=1.04:gamma=1.03:saturation=1.05")
    elif preset == "cool_moody":
        filters.append("colorbalance=rs=-0.07:gs=-0.02:bs=0.09:rm=-0.03:gm=0.00:bm=0.05")
        filters.append("eq=contrast=1.08:saturation=0.88:brightness=-0.02")
    elif preset == "vibrant_anime":
        filters.append("eq=contrast=1.06:saturation=1.22:gamma=1.02")
    elif preset == "high_contrast_bw":
        filters.append("hue=s=0")
        filters.append("eq=contrast=1.24:brightness=-0.02")
    elif preset == "soft_pastel":
        filters.append("eq=contrast=0.92:saturation=0.88:brightness=0.04:gamma=1.06")

    # 4. Fine Tone Sliders (`eq` + `colorbalance` temperature)
    bri = max(-0.5, min(0.5, float(polish_cfg.get("brightness", 0.0))))
    con = max(0.5, min(1.5, float(polish_cfg.get("contrast", 1.0))))
    sat = max(0.0, min(2.0, float(polish_cfg.get("saturation", 1.0))))
    gam = max(0.5, min(2.0, float(polish_cfg.get("gamma", 1.0))))
    if (
        abs(bri) > 0.005
        or abs(con - 1.0) > 0.005
        or abs(sat - 1.0) > 0.005
        or abs(gam - 1.0) > 0.005
    ):
        filters.append(
            f"eq=brightness={bri:.3f}:contrast={con:.3f}:saturation={sat:.3f}:gamma={gam:.3f}"
        )

    temp = max(-1.0, min(1.0, float(polish_cfg.get("temperature", 0.0))))
    if abs(temp) > 0.005:
        r_shift = temp * 0.22
        b_shift = -temp * 0.22
        filters.append(f"colorbalance=rm={r_shift:.3f}:bm={b_shift:.3f}:rh={r_shift * 0.7:.3f}:bh={b_shift * 0.7:.3f}")

    # 5. Custom 3D LUT (`.cube`)
    lut_raw = polish_cfg.get("lut_path")
    if isinstance(lut_raw, str) and lut_raw.strip() and project_root is not None:
        lut_abs = resolve_safe_project_file(project_root, lut_raw)
        if not lut_abs.is_file():
            raise FileNotFoundError(f"3D LUT file not found: `{lut_raw}`")
        escaped = _escape_ffmpeg_filter_path(lut_abs)
        filters.append(f"lut3d=file='{escaped}'")

    # 6. Vignette
    vig = max(0.0, min(1.0, float(polish_cfg.get("vignette", 0.0))))
    if vig > 0.005:
        angle = 0.25 + vig * 0.75
        filters.append(f"vignette=angle={angle:.3f}")

    # 7. Photographic Film Grain (always LAST so grain is never blurred/interpolated!)
    grain = normalize_post_process_key(polish_cfg.get("film_grain"), "off")
    g_str = max(0.0, min(1.0, float(polish_cfg.get("film_grain_strength", 0.35))))
    if grain != "off" and g_str > 0.005:
        base_amp = {"fine_35mm": 6.0, "medium_film": 11.0, "heavy_16mm": 18.0}.get(grain, 6.0)
        amp = max(1, int(round(base_amp * (0.4 + 1.2 * g_str))))
        flags = "t+u" if grain != "heavy_16mm" else "t"
        filters.append(f"noise=alls={amp}:allf={flags}")

    return filters


def build_atempo_chain(speed_factor: float) -> list[str]:
    """Decomposes an arbitrary speed factor (`0.25..=2.0`) into valid FFmpeg `atempo` stages
    (each strictly inside `[0.5, 2.0]`)."""
    speed = max(0.25, min(2.0, float(speed_factor)))
    if abs(speed - 1.0) <= 0.01:
        return []
    chain: list[str] = []
    remaining = speed
    while remaining < 0.5 - 1e-4:
        chain.append("atempo=0.5")
        remaining /= 0.5
    while remaining > 2.0 + 1e-4:
        chain.append("atempo=2.0")
        remaining /= 2.0
    chain.append(f"atempo={remaining:.4f}")
    return chain


_MP4_COPY_AUDIO_CODECS = {"aac", "mp3", "ac3", "eac3", "alac"}

_CODEC_ALLOWED_EXTS: dict[str, set[str]] = {
    "h264": {".mp4", ".mov", ".mkv", ".m4v"},
    "h265": {".mp4", ".mov", ".mkv", ".m4v"},
    "prores_422_hq": {".mov", ".mkv"},
    "vp9": {".webm", ".mkv"},
}


def validate_codec_output_extension(encoding_cfg: dict[str, Any], out_path: Path) -> None:
    """Raises a clear `ValueError` if `out_path`'s container extension cannot hold `codec`."""
    codec = normalize_post_process_key(encoding_cfg.get("codec"), "h264")
    allowed = _CODEC_ALLOWED_EXTS.get(codec)
    ext = out_path.suffix.lower()
    if allowed and ext and ext not in allowed:
        expected = ", ".join(sorted(allowed))
        raise ValueError(
            f"Output file `{out_path.name}` has extension `{ext}` which is incompatible with codec `{codec}` (expected one of: {expected})"
        )


def build_bt709_format_filter() -> str:
    """Ensures RGB -> YUV conversion uses BT.709 limited-range matrix so QuickTime/macOS
    and web browsers render colors without BT.601 gamma/tint shifts."""
    return "scale=out_color_matrix=bt709:out_range=tv"


def build_encoder_args(encoding_cfg: dict[str, Any]) -> list[str]:
    """Constructs FFmpeg video codec, pixel format, BT.709 color tags, quality/CRF, and container flags."""
    codec = normalize_post_process_key(encoding_cfg.get("codec"), "h264")
    use_10bit = bool(encoding_cfg.get("bit_depth_10bit", False))
    bt709_tags = [
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
    ]

    if codec == "h265":
        crf = max(12, min(34, int(encoding_cfg.get("crf", 20))))
        pix_fmt = "yuv420p10le" if use_10bit else "yuv420p"
        return [
            "-c:v",
            "libx265",
            "-preset",
            "medium",
            "-crf",
            str(crf),
            "-x265-params",
            "log-level=error",
            "-pix_fmt",
            pix_fmt,
            *bt709_tags,
            "-tag:v",
            "hvc1",
            "-movflags",
            "+faststart",
        ]
    if codec == "prores_422_hq":
        return [
            "-c:v",
            "prores_ks",
            "-profile:v",
            "3",
            "-vendor",
            "apl0",
            "-pix_fmt",
            "yuv422p10le",
            *bt709_tags,
        ]
    if codec == "vp9":
        crf = max(15, min(45, int(encoding_cfg.get("crf", 28))))
        pix_fmt = "yuv420p10le" if use_10bit else "yuv420p"
        return [
            "-c:v",
            "libvpx-vp9",
            "-b:v",
            "0",
            "-crf",
            str(crf),
            "-deadline",
            "good",
            "-cpu-used",
            "2",
            "-row-mt",
            "1",
            "-pix_fmt",
            pix_fmt,
            *bt709_tags,
        ]
    # Default: H.264 MP4 universal playback
    crf = max(10, min(30, int(encoding_cfg.get("crf", 18))))
    return [
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        *bt709_tags,
        "-movflags",
        "+faststart",
    ]


def build_audio_mux_args(
    encoding_cfg: dict[str, Any],
    *,
    has_source_audio: bool,
    speed_factor: float = 1.0,
    audio_input_idx: int = 1,
    source_audio_codec: str | None = None,
) -> list[str]:
    """Constructs FFmpeg audio mapping + codec/atempo args matching the container format."""
    audio_mode = str(encoding_cfg.get("audio_mode", "keep_original")).lower()
    if audio_mode == "strip_audio" or not has_source_audio:
        return ["-an"]

    codec = normalize_post_process_key(encoding_cfg.get("codec"), "h264")
    atempo = build_atempo_chain(speed_factor)
    args = ["-map", f"{audio_input_idx}:a:0?"]
    src_ac = source_audio_codec.lower() if isinstance(source_audio_codec, str) else None
    can_copy_mp4 = src_ac is None or src_ac in _MP4_COPY_AUDIO_CODECS
    if not atempo and codec in ("h264", "h265") and can_copy_mp4:
        # Fast lossless audio copy when speed == 1.0 and source codec is MP4-compatible
        args += ["-c:a", "copy"]
        return args

    if atempo:
        args += ["-af", ",".join(atempo)]
    if codec == "vp9":
        args += ["-c:a", "libopus", "-b:a", "192k"]
    elif codec == "prores_422_hq":
        args += ["-c:a", "pcm_s16le"]
    else:
        args += ["-c:a", "aac", "-b:a", "192k"]
    return args
