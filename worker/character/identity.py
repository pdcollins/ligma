"""Fast cross-platform CPU face identity consistency scoring, pose/yaw estimation, and deduplication.

Uses OpenCV YuNet (`cv2.FaceDetectorYN`) + SFace ONNX (`cv2.FaceRecognizerSF`, ~37 MB) so it
works identically on macOS Apple Silicon, Linux, and Windows with zero C++ compilation.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def compute_dhash(img: Any, hash_size: int = 8) -> int:
    """Computes a 64-bit perceptual difference hash (dHash) using PIL only."""
    from PIL import Image

    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = gray.tobytes()
    bits = 0
    row_stride = hash_size + 1
    for y in range(hash_size):
        row_off = y * row_stride
        for x in range(hash_size):
            bits = (bits << 1) | (1 if pixels[row_off + x] > pixels[row_off + x + 1] else 0)
    return bits


def hamming_distance(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


def cosine_similarity(vec_a: Any, vec_b: Any) -> float:
    """Computes cosine similarity clamped to `[0.0, 1.0]`."""
    import numpy as np

    a = np.asarray(vec_a, dtype=np.float32).reshape(-1)
    b = np.asarray(vec_b, dtype=np.float32).reshape(-1)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-8:
        return 0.0
    sim = float(np.dot(a, b) / denom)
    return max(0.0, min(1.0, sim))


def estimate_yaw_bucket(
    eye_a_x: float,
    eye_b_x: float,
    nose_x: float,
    bbox_x: float | None = None,
    bbox_w: float | None = None,
) -> tuple[str, float]:
    """Estimates discrete head yaw bucket from horizontal eye & nose landmarks.

    Returns `(bucket_name, normalized_nose_pos)` where `0.5` is dead-center front,
    `< 0.5` is looking toward viewer-left (`three_quarter_left` / `profile_left`), and
    `> 0.5` is looking toward viewer-right (`three_quarter_right` / `profile_right`).
    """
    left_x = min(float(eye_a_x), float(eye_b_x))
    right_x = max(float(eye_a_x), float(eye_b_x))
    eye_span = right_x - left_x
    if eye_span < 4.0 and bbox_x is not None and bbox_w is not None and bbox_w > 4.0:
        ratio = (float(nose_x) - float(bbox_x)) / float(bbox_w)
    elif eye_span < 1e-4:
        return ("front", 0.5)
    else:
        ratio = (float(nose_x) - left_x) / eye_span

    # When head turns far enough that eyes overlap closely relative to bbox width, treat as profile.
    if bbox_w is not None and bbox_w > 8.0 and (eye_span / float(bbox_w)) < 0.22:
        center = float(bbox_x or left_x) + float(bbox_w) * 0.5
        return ("profile_left" if float(nose_x) < center else "profile_right", ratio)

    if ratio < 0.14:
        return ("profile_left", ratio)
    if ratio < 0.34:
        return ("three_quarter_left", ratio)
    if ratio <= 0.66:
        return ("front", ratio)
    if ratio <= 0.86:
        return ("three_quarter_right", ratio)
    return ("profile_right", ratio)


def _compute_face_sharpness(bgr: Any, bbox: tuple[int, int, int, int]) -> float:
    """Normalized Laplacian focus score in `[0.0, 1.0]` inside the face region."""
    import cv2

    h, w = bgr.shape[:2]
    x, y, bw, bh = bbox
    x0 = max(0, min(w - 1, x))
    y0 = max(0, min(h - 1, y))
    x1 = max(x0 + 1, min(w, x + bw))
    y1 = max(y0 + 1, min(h, y + bh))
    roi = bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return 0.0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Normalize ROI size so sharpness is comparable across close-ups and full-body shots.
    if gray.shape[0] != 128 or gray.shape[1] != 128:
        gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Map typical photographic Laplacian variance (~20..500) smoothly to [0, 1].
    return max(0.0, min(1.0, math.log1p(max(0.0, var)) / math.log1p(500.0)))


def _detect_largest_face(detector: Any, bgr: Any) -> Any | None:
    h, w = bgr.shape[:2]
    if h < 16 or w < 16:
        return None
    detector.setInputSize((w, h))
    _, faces = detector.detect(bgr)
    if faces is None or len(faces) == 0:
        return None
    return max(faces, key=lambda f: float(f[2]) * float(f[3]))


def _load_bgr(path: Path) -> tuple[Any, Any]:
    """Loads `(PIL.Image RGB, OpenCV BGR ndarray)` safely with EXIF orientation applied."""
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    with Image.open(path) as raw:
        rgb_pil = ImageOps.exif_transpose(raw).convert("RGB")
        rgb_pil.load()
    rgb_arr = np.asarray(rgb_pil)
    bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
    return rgb_pil, bgr


def _resolve_face_models(offline: bool = False) -> tuple[Path | None, Path | None, list[str]]:
    """Resolves cached (or downloaded) YuNet + SFace ONNX weights cleanly."""
    from ..postprocess.models import _find_cached_snapshot_file, resolve_weight_file

    warnings: list[str] = []
    yunet_path: Path | None = None
    sface_path: Path | None = None

    if offline:
        yunet_path = _find_cached_snapshot_file(
            "opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx"
        )
        sface_path = _find_cached_snapshot_file(
            "opencv/face_recognition_sface", "face_recognition_sface_2021dec.onnx"
        )
    else:
        try:
            yunet_path = resolve_weight_file("yunet")
        except Exception as exc:
            warnings.append(f"YuNet face detector unavailable: {exc}")
        try:
            sface_path = resolve_weight_file("sface")
        except Exception as exc:
            warnings.append(f"SFace identity model unavailable: {exc}")

    return yunet_path, sface_path, warnings


def score_candidates(
    hero_paths: list[Path],
    candidates: list[dict[str, Any]],
    *,
    offline: bool = False,
    dup_hamming_threshold: int = 6,
) -> dict[str, Any]:
    """Scores candidate images against `hero_paths` (first entry = primary Hero, rest = anchors).

    Returns:
        {
          "ok": True,
          "engine": "opencv_sface" | "dhash_only",
          "hero_faces_detected": int,
          "warnings": list[str],
          "results": [
            {
              "output_id": str,
              "identity_score": float | None,
              "face_detected": bool,
              "face_px": int,
              "sharpness": float,
              "yaw_bucket": str | None,
              "duplicate_of": str | None,
            }, ...
          ]
        }
    """
    warnings: list[str] = []
    try:
        import cv2
    except Exception as exc:
        return {
            "ok": False,
            "engine": "unavailable",
            "hero_faces_detected": 0,
            "warnings": [f"OpenCV (`cv2`) is not installed in the Python worker environment: {exc}"],
            "results": [],
        }

    yunet_path, sface_path, resolve_warns = _resolve_face_models(offline=offline)
    warnings.extend(resolve_warns)

    detector = None
    recognizer = None
    engine = "dhash_only"

    if yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
        try:
            detector = cv2.FaceDetectorYN.create(
                str(yunet_path), "", (320, 320), score_threshold=0.55, nms_threshold=0.35, top_k=10
            )
        except Exception as exc:
            warnings.append(f"Failed initializing YuNet detector: {exc}")

    if detector is not None and sface_path is not None and hasattr(cv2, "FaceRecognizerSF"):
        try:
            recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
            engine = "opencv_sface"
        except Exception as exc:
            warnings.append(f"Failed initializing SFace recognizer: {exc}")

    hero_embeddings: list[tuple[Any, float]] = []
    if detector is not None and recognizer is not None:
        for idx, hp in enumerate(hero_paths):
            if not hp.is_file():
                continue
            try:
                _, bgr = _load_bgr(hp)
                face = _detect_largest_face(detector, bgr)
                if face is not None:
                    aligned = recognizer.alignCrop(bgr, face)
                    feat = recognizer.feature(aligned)
                    # Primary hero keeps weight 1.0; promoted Stage 1 anchors get 0.96 so hero stays authoritative.
                    weight = 1.0 if idx == 0 else 0.96
                    hero_embeddings.append((feat, weight))
            except Exception as exc:
                warnings.append(f"Could not extract hero face from {hp.name}: {exc}")

    if engine == "opencv_sface" and not hero_embeddings:
        warnings.append(
            "No human face was detected in the hero reference image (normal for stylized, anime, or non-human characters). Consider using Vision LLM scoring."
        )

    seen_hashes: list[tuple[str, int]] = []
    results: list[dict[str, Any]] = []

    for cand in candidates:
        out_id = str(cand.get("output_id") or "")
        path = Path(str(cand.get("abs_path") or ""))
        entry: dict[str, Any] = {
            "output_id": out_id,
            "identity_score": None,
            "face_detected": False,
            "face_px": 0,
            "sharpness": 0.0,
            "yaw_bucket": None,
            "duplicate_of": None,
        }
        if not path.is_file():
            results.append(entry)
            continue

        try:
            rgb_pil, bgr = _load_bgr(path)
        except Exception as exc:
            warnings.append(f"Skipped unreadable image {path.name}: {exc}")
            results.append(entry)
            continue

        dh = compute_dhash(rgb_pil)
        for prev_id, prev_hash in seen_hashes:
            if hamming_distance(dh, prev_hash) <= dup_hamming_threshold:
                entry["duplicate_of"] = prev_id
                break
        if entry["duplicate_of"] is None:
            seen_hashes.append((out_id, dh))

        if detector is not None:
            face = _detect_largest_face(detector, bgr)
            if face is not None:
                entry["face_detected"] = True
                bx, by, bw, bh = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                entry["face_px"] = max(0, min(bw, bh))
                entry["sharpness"] = round(_compute_face_sharpness(bgr, (bx, by, bw, bh)), 4)
                yaw_bucket, _ = estimate_yaw_bucket(
                    float(face[4]),
                    float(face[6]),
                    float(face[8]),
                    bbox_x=float(face[0]),
                    bbox_w=float(face[2]),
                )
                entry["yaw_bucket"] = yaw_bucket

                if recognizer is not None and hero_embeddings:
                    try:
                        aligned = recognizer.alignCrop(bgr, face)
                        feat = recognizer.feature(aligned)
                        best_sim = 0.0
                        for ref_feat, weight in hero_embeddings:
                            # Use OpenCV's cosine metric (consistent with unit-norm dot product)
                            sim = cosine_similarity(ref_feat, feat) * weight
                            if sim > best_sim:
                                best_sim = sim
                        entry["identity_score"] = round(max(0.0, min(1.0, best_sim)), 4)
                    except Exception as exc:
                        warnings.append(f"SFace comparison failed for {path.name}: {exc}")

        results.append(entry)

    return {
        "ok": True,
        "engine": engine,
        "hero_faces_detected": len(hero_embeddings),
        "warnings": warnings,
        "results": results,
    }
