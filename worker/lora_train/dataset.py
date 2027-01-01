"""Dataset preparation, aspect-ratio bucketing, optional face-aware cropping, and caption resolution."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass(frozen=True)
class TrainingSampleSpec:
    path: Path
    caption: str
    width: int
    height: int


def effective_trigger_phrase(lora_cfg: dict[str, Any]) -> str:
    tw = str(lora_cfg.get("trigger_word") or "").strip()
    ct = str(lora_cfg.get("class_token") or "").strip()
    if not tw and not ct:
        return ""
    if tw and not ct:
        return tw
    if ct and not tw:
        return ct
    if ct.lower() in tw.lower():
        return tw
    return f"{tw} {ct}"


def effective_sample_prompt(lora_cfg: dict[str, Any]) -> str:
    raw = str(lora_cfg.get("sample_prompt") or "").strip()
    if raw:
        return raw
    phrase = effective_trigger_phrase(lora_cfg) or "the trained subject"
    preset = str(lora_cfg.get("preset") or "character").lower()
    if preset == "character":
        return (
            f"Editorial portrait photograph of {phrase} looking toward the camera in natural "
            "window light, crisp skin texture, 85mm lens, shallow depth of field"
        )
    if preset == "style":
        return (
            f"A sunlit coastal street with stone houses and a small cafe, in {phrase}, "
            "rich detail and balanced composition"
        )
    if preset == "object":
        return (
            f"Studio product photograph of {phrase} resting on a matte slate table, "
            "soft directional key light, crisp detail"
        )
    if preset == "clothing":
        return (
            f"Full-body fashion photograph of a person wearing {phrase}, walking along a city "
            "sidewalk in soft afternoon light"
        )
    return f"High-detail photograph featuring {phrase}, natural balanced lighting, crisp composition"


def resolve_sample_caption(
    img_path: Path,
    idx: int,
    input_descriptions: list[Any],
    lora_cfg: dict[str, Any],
) -> str:
    """Resolves the training caption for input `idx`:
    1. Explicit per-input caption (`item.input_descriptions[idx]`)
    2. Sibling `.txt` sidecar file next to `img_path`
    3. `lora_train.default_caption`
    4. Effective trigger phrase fallback
    """
    caption = ""
    if idx < len(input_descriptions) and isinstance(input_descriptions[idx], str):
        caption = input_descriptions[idx].strip()

    if not caption:
        sidecar = img_path.with_suffix(".txt")
        if sidecar.is_file():
            try:
                caption = sidecar.read_text(encoding="utf-8").strip()
            except Exception:
                caption = ""

    if not caption:
        caption = str(lora_cfg.get("default_caption") or "").strip()

    phrase = effective_trigger_phrase(lora_cfg)
    preset = str(lora_cfg.get("preset") or "character").lower()

    if not caption:
        return phrase if phrase else "a photograph"

    # Strip accidental Vision reference prefixes like "Reference 1: " if present.
    low = caption.lower()
    if low.startswith("reference ") and ":" in caption[:20]:
        caption = caption.split(":", 1)[1].strip()

    # For non-custom presets, make sure a trigger word is present so the LoRA learns it.
    # If the caption already carries one of the LoRA's secondary concept triggers (e.g. a
    # standalone close-up product photo of signature footwear), do NOT prepend the primary
    # character trigger onto it so the character identity never bleeds onto disembodied objects.
    raw_sec = lora_cfg.get("secondary_triggers")
    sec_triggers: list[str] = []
    if isinstance(raw_sec, list):
        for s in raw_sec:
            if not isinstance(s, str):
                continue
            low_s = s.strip().lower()
            if not low_s:
                continue
            sec_triggers.append(low_s)
            for prefix in ("wearing ", "dressed in ", "sporting ", "carrying ", "holding "):
                if low_s.startswith(prefix):
                    stripped = low_s[len(prefix) :].strip()
                    if stripped:
                        sec_triggers.append(stripped)
                    break
    cap_low = caption.lower()
    has_secondary = any(st in cap_low for st in sec_triggers)
    tw = str(lora_cfg.get("trigger_word") or "").strip()
    if phrase and tw and tw.lower() not in cap_low and not has_secondary and preset != "custom":
        if preset == "style":
            caption = f"{caption}, in {phrase}"
        else:
            caption = f"{phrase}, {caption}"

    return caption


def choose_bucket(
    src_w: int,
    src_h: int,
    target_res: int,
    *,
    align: int = 16,
    aspect_bucketing: bool = True,
    min_dim: int = 256,
) -> tuple[int, int]:
    """Computes an `align`-divisible `(width, height)` bucket matching `target_res^2` area."""
    snapped_target = max(min_dim, int(round(target_res / align)) * align)
    if not aspect_bucketing or src_w <= 0 or src_h <= 0:
        return (snapped_target, snapped_target)

    aspect = max(0.35, min(2.85, float(src_w) / float(src_h)))
    target_area = float(snapped_target * snapped_target)
    raw_w = math.sqrt(target_area * aspect)
    raw_h = target_area / max(raw_w, 1.0)

    w = max(min_dim, int(round(raw_w / align)) * align)
    h = max(min_dim, int(round(raw_h / align)) * align)
    return (w, h)


def _detect_primary_face_center(img: Any) -> tuple[float, float] | None:
    """Best-effort normalized `(cx, cy)` of the largest detected face using OpenCV YuNet or Haar
    cascade if installed. Returns `None` cleanly if OpenCV or face weights are unavailable."""
    try:
        import cv2
        import numpy as np
    except Exception:
        return None

    rgb = np.asarray(img)
    h, w = rgb.shape[:2]
    if h < 32 or w < 32:
        return None

    # Try YuNet from ligma's curated HF weight cache first (zero network download).
    try:
        from ..postprocess.models import CURATED_WEIGHT_MIRRORS, _find_cached_snapshot_file

        yunet_path = None
        for repo_id, filename in CURATED_WEIGHT_MIRRORS.get("yunet", []):
            found = _find_cached_snapshot_file(repo_id, filename)
            if found is not None:
                yunet_path = found
                break
        if yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            det = cv2.FaceDetectorYN.create(str(yunet_path), "", (w, h), 0.6, 0.3, 10)
            _, faces = det.detect(bgr)
            if faces is not None and len(faces) > 0:
                # Pick largest face box `[x, y, bw, bh, ...]`
                best = max(faces, key=lambda f: float(f[2]) * float(f[3]))
                cx = (float(best[0]) + float(best[2]) * 0.5) / float(w)
                cy = (float(best[1]) + float(best[3]) * 0.5) / float(h)
                return (max(0.0, min(1.0, cx)), max(0.0, min(1.0, cy)))
    except Exception:
        pass

    # Lightweight OpenCV built-in Haar cascade fallback (zero download).
    try:
        cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
        if cascade_dir:
            xml = Path(cascade_dir) / "haarcascade_frontalface_default.xml"
            if xml.is_file():
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                clf = cv2.CascadeClassifier(str(xml))
                faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(32, 32))
                if len(faces) > 0:
                    best = max(faces, key=lambda f: int(f[2]) * int(f[3]))
                    cx = (float(best[0]) + float(best[2]) * 0.5) / float(w)
                    cy = (float(best[1]) + float(best[3]) * 0.5) / float(h)
                    return (max(0.0, min(1.0, cx)), max(0.0, min(1.0, cy)))
    except Exception:
        pass

    return None


def crop_and_resize_for_bucket(
    img: Any,
    target_w: int,
    target_h: int,
    *,
    face_aware: bool = False,
) -> Any:
    """Aspect-preserving cover-crop + LANCZOS resize to `(target_w, target_h)`.
    When `face_aware=True`, biases the crop window toward the detected face (upper-center
    bias for portraits) so faces and heads are never clipped."""
    from PIL import Image, ImageOps

    rgb = ImageOps.exif_transpose(img).convert("RGB")
    src_w, src_h = rgb.size
    if src_w == target_w and src_h == target_h:
        return rgb

    scale = max(float(target_w) / float(src_w), float(target_h) / float(src_h))
    scaled_w = max(target_w, int(round(src_w * scale)))
    scaled_h = max(target_h, int(round(src_h * scale)))
    resized = rgb.resize((scaled_w, scaled_h), Image.Resampling.LANCZOS)

    anchor_x, anchor_y = 0.5, 0.5
    if face_aware:
        face_center = _detect_primary_face_center(resized)
        if face_center is not None:
            anchor_x, anchor_y = face_center
        elif scaled_h > target_h:
            # Gentle upper-third portrait bias if no face box was detected.
            anchor_y = 0.35

    max_left = max(0, scaled_w - target_w)
    max_top = max(0, scaled_h - target_h)
    left = int(round(anchor_x * scaled_w - target_w * 0.5))
    top = int(round(anchor_y * scaled_h - target_h * 0.5))
    left = max(0, min(max_left, left))
    top = max(0, min(max_top, top))
    return resized.crop((left, top, left + target_w, top + target_h))


def collect_training_samples(
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    lora_cfg: dict[str, Any],
    *,
    align: int = 16,
) -> list[TrainingSampleSpec]:
    """Resolves all image inputs + captions + target `(width, height)` buckets."""
    from PIL import Image, ImageOps

    target_res = int(lora_cfg.get("resolution") or 768)
    aspect_bucketing = bool(lora_cfg.get("aspect_bucketing", True))
    input_descriptions = list(item.get("input_descriptions") or [])

    samples: list[TrainingSampleSpec] = []
    for idx, entry in enumerate(resolved_inputs):
        role = str(entry.get("role") or "training_sample").lower()
        if role not in ("training_sample", "reference"):
            continue
        p = project_root / str(entry["path"])
        if not p.is_file():
            raise FileNotFoundError(f"Training image not found: `{entry['path']}`")
        if p.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f"Unsupported LoRA training image format: `{entry['path']}`")
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im)
            src_w, src_h = im.size
        bw, bh = choose_bucket(
            src_w,
            src_h,
            target_res,
            align=align,
            aspect_bucketing=aspect_bucketing,
        )
        caption = resolve_sample_caption(p, idx, input_descriptions, lora_cfg)
        samples.append(TrainingSampleSpec(path=p, caption=caption, width=bw, height=bh))

    if not samples:
        raise ValueError(
            "LoRA Trainer requires at least one training image input (.png, .jpg, .jpeg, .webp)."
        )

    sys.stderr.write(
        f"[ligma-lora] prepared {len(samples)} training image(s) at target ~{target_res}px "
        f"(bucketing={'on' if aspect_bucketing else 'off'})\n"
    )
    return samples
