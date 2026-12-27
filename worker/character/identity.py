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
    if not math.isfinite(denom) or denom <= 1e-8:
        return 0.0
    sim = float(np.dot(a, b) / denom)
    if not math.isfinite(sim):
        return 0.0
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
        center = float(bbox_x if bbox_x is not None else left_x) + float(bbox_w) * 0.5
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
        interp = cv2.INTER_AREA if (gray.shape[0] > 128 or gray.shape[1] > 128) else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (128, 128), interpolation=interp)
    var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if not math.isfinite(var):
        return 0.0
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


def _find_cached_curated_weight(key: str) -> Path | None:
    from ..postprocess.models import CURATED_WEIGHT_MIRRORS, _find_cached_snapshot_file

    for repo, filename in CURATED_WEIGHT_MIRRORS.get(key, []):
        found = _find_cached_snapshot_file(repo, filename)
        if found is not None:
            return found
    return None


def _resolve_single_weight(key: str, *, offline: bool) -> tuple[Path | None, str | None]:
    from ..postprocess.models import resolve_weight_file

    if offline:
        return _find_cached_curated_weight(key), None
    try:
        return resolve_weight_file(key), None
    except Exception as exc:
        return None, str(exc)


def _resolve_face_models(
    offline: bool = False,
    prefer_arcface: bool = False,
) -> tuple[Path | None, Path | None, Path | None, list[str]]:
    """Resolves cached (or downloaded) YuNet and optional ArcFace ONNX weights.
    SFace is resolved lazily only if ArcFace is not selected or fails to initialize."""
    warnings: list[str] = []
    yunet_path, yunet_err = _resolve_single_weight("yunet", offline=offline)
    if yunet_err:
        warnings.append(f"YuNet face detector unavailable: {yunet_err}")

    arcface_path: Path | None = None
    if prefer_arcface:
        arcface_path, arc_err = _resolve_single_weight("arcface_r50", offline=offline)
        if arc_err:
            warnings.append(f"ArcFace R50 unavailable (falling back to OpenCV SFace): {arc_err}")

    sface_path: Path | None = None
    if not prefer_arcface or arcface_path is None:
        sface_path, sface_err = _resolve_single_weight("sface", offline=offline)
        if sface_err:
            warnings.append(f"SFace identity model unavailable: {sface_err}")

    return yunet_path, sface_path, arcface_path, warnings


# Standard InsightFace ArcFace 112x112 5-point reference landmarks
_ARCFACE_112_LANDMARKS = (
    (38.2946, 51.6963),
    (73.5318, 51.5014),
    (56.0252, 71.7366),
    (41.5493, 92.3655),
    (70.7299, 92.2041),
)


def align_face_arcface_112(bgr: Any, face_row: Any) -> Any | None:
    """5-point similarity affine alignment to ArcFace's canonical 112x112 crop."""
    import cv2
    import numpy as np

    # YuNet landmarks: right-eye (viewer-left), left-eye (viewer-right), nose, right-mouth, left-mouth
    src = np.array(
        [
            [float(face_row[4]), float(face_row[5])],
            [float(face_row[6]), float(face_row[7])],
            [float(face_row[8]), float(face_row[9])],
            [float(face_row[10]), float(face_row[11])],
            [float(face_row[12]), float(face_row[13])],
        ],
        dtype=np.float32,
    )
    dst = np.array(_ARCFACE_112_LANDMARKS, dtype=np.float32)
    m_mat, _ = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    if m_mat is None:
        return None
    return cv2.warpAffine(
        bgr, m_mat, (112, 112), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
    )


class _ArcFaceOnnxEmbedder:
    """Zero-compile InsightFace ArcFace ResNet-50 embedder powered purely by `onnxruntime`."""

    def __init__(self, onnx_path: Path) -> None:
        import onnxruntime as ort  # type: ignore[import-not-found]

        self._sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self._input_name = self._sess.get_inputs()[0].name

    def embed(self, bgr: Any, face_row: Any) -> Any | None:
        import cv2
        import numpy as np

        aligned = align_face_arcface_112(bgr, face_row)
        if aligned is None:
            return None
        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB).astype(np.float32)
        blob = np.ascontiguousarray(((rgb - 127.5) / 127.5).transpose(2, 0, 1)[None, :, :, :])
        out = self._sess.run(None, {self._input_name: blob})[0]
        vec = np.asarray(out, dtype=np.float32).reshape(-1)
        norm = float(np.linalg.norm(vec))
        return (vec / norm) if norm > 1e-8 else vec


def score_candidates(
    hero_paths: list[Path],
    candidates: list[dict[str, Any]],
    *,
    anchor_refs: list[dict[str, Any]] | None = None,
    dedup_peers: list[dict[str, Any]] | None = None,
    offline: bool = False,
    prefer_arcface: bool = False,
    dup_hamming_threshold: int = 6,
) -> dict[str, Any]:
    """Scores candidate images against primary `hero_paths` (and optional `anchor_refs` for Stage 2).

    Stage 1 anchor candidates are compared strictly against `hero_paths` (never against promoted
    anchors or themselves). Stage 2 candidates compare against both `hero_paths` (weight 1.0) and
    `anchor_refs` (weight 0.96, skipping any self-match). Perceptual dHash deduplication only flags
    duplicates across distinct `shot_id`s when `shot_id` is supplied, seeding selected candidates
    ahead of unselected alternatives.

    Returns:
        {
          "ok": True,
          "engine": "arcface_r50" | "opencv_sface" | "dhash_only",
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

    yunet_path, sface_path, arcface_path, resolve_warns = _resolve_face_models(
        offline=offline, prefer_arcface=prefer_arcface
    )
    warnings.extend(resolve_warns)

    detector = None
    recognizer = None
    arcface_embedder: _ArcFaceOnnxEmbedder | None = None
    engine = "dhash_only"

    if yunet_path is not None and hasattr(cv2, "FaceDetectorYN"):
        try:
            detector = cv2.FaceDetectorYN.create(
                str(yunet_path), "", (320, 320), score_threshold=0.55, nms_threshold=0.35, top_k=10
            )
        except Exception as exc:
            warnings.append(f"Failed initializing YuNet detector: {exc}")

    if detector is not None and prefer_arcface and arcface_path is not None:
        try:
            arcface_embedder = _ArcFaceOnnxEmbedder(arcface_path)
            engine = "arcface_r50"
        except Exception as exc:
            warnings.append(f"ArcFace ONNX init failed (falling back to OpenCV SFace): {exc}")
            if sface_path is None:
                sface_path, sface_err = _resolve_single_weight("sface", offline=offline)
                if sface_err:
                    warnings.append(f"SFace identity model unavailable: {sface_err}")

    if (
        detector is not None
        and arcface_embedder is None
        and sface_path is not None
        and hasattr(cv2, "FaceRecognizerSF")
    ):
        try:
            recognizer = cv2.FaceRecognizerSF.create(str(sface_path), "")
            engine = "opencv_sface"
        except Exception as exc:
            warnings.append(f"Failed initializing SFace recognizer: {exc}")

    def _extract_embedding(bgr_img: Any, face_row: Any) -> Any | None:
        if arcface_embedder is not None:
            return arcface_embedder.embed(bgr_img, face_row)
        if recognizer is not None:
            aligned = recognizer.alignCrop(bgr_img, face_row)
            return recognizer.feature(aligned)
        return None

    hero_embeddings: list[tuple[Any, float, Path]] = []
    anchor_embeddings: list[tuple[Any, float, str, Path]] = []
    if detector is not None and (arcface_embedder is not None or recognizer is not None):
        for hp in hero_paths:
            if not hp.is_file():
                continue
            try:
                _, bgr = _load_bgr(hp)
                face = _detect_largest_face(detector, bgr)
                if face is not None:
                    feat = _extract_embedding(bgr, face)
                    if feat is not None:
                        hero_embeddings.append((feat, 1.0, hp.resolve()))
            except Exception as exc:
                warnings.append(f"Could not extract hero face from {hp.name}: {exc}")

        for aref in anchor_refs or []:
            ap = Path(str(aref.get("abs_path") or ""))
            aoid = str(aref.get("output_id") or "")
            if not ap.is_file():
                continue
            try:
                _, bgr = _load_bgr(ap)
                face = _detect_largest_face(detector, bgr)
                if face is not None:
                    feat = _extract_embedding(bgr, face)
                    if feat is not None:
                        anchor_embeddings.append((feat, 0.96, aoid, ap.resolve()))
            except Exception as exc:
                warnings.append(f"Could not extract anchor face from {ap.name}: {exc}")

    if engine in ("opencv_sface", "arcface_r50") and not hero_embeddings:
        warnings.append(
            "No human face was detected in the hero reference image (normal for stylized, anime, or non-human characters). Consider using Vision LLM scoring."
        )

    results: list[dict[str, Any]] = []
    cand_hashes: list[tuple[int, str, str, bool, int]] = []

    for idx, cand in enumerate(candidates):
        out_id = str(cand.get("output_id") or "")
        path = Path(str(cand.get("abs_path") or ""))
        shot_id = str(cand.get("shot_id") or "")
        stage = str(cand.get("stage") or "").strip().lower()
        is_selected = bool(cand.get("selected", False))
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
        cand_hashes.append((idx, out_id, shot_id, is_selected, dh))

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

                if hero_embeddings or (stage != "stage1" and anchor_embeddings):
                    try:
                        feat = _extract_embedding(bgr, face)
                        if feat is not None:
                            resolved_cand = path.resolve()
                            best_sim = 0.0
                            compared = False
                            for ref_feat, weight, _ref_p in hero_embeddings:
                                sim = cosine_similarity(ref_feat, feat) * weight
                                compared = True
                                if sim > best_sim:
                                    best_sim = sim
                            # Stage 1 anchors are scored strictly against primary Hero reference(s)
                            # so promoted anchors never self-score at 0.96.
                            if stage != "stage1":
                                for ref_feat, weight, aoid, apath in anchor_embeddings:
                                    if (aoid and aoid == out_id) or apath == resolved_cand:
                                        continue
                                    sim = cosine_similarity(ref_feat, feat) * weight
                                    compared = True
                                    if sim > best_sim:
                                        best_sim = sim
                            if compared:
                                entry["identity_score"] = round(max(0.0, min(1.0, best_sim)), 4)
                    except Exception as exc:
                        warnings.append(f"Face identity comparison failed for {path.name}: {exc}")

        results.append(entry)

    # Cross-shot dHash deduplication: seed already-scored peers from other shots first (for
    # incremental scoring), then selected candidates ahead of unselected alternatives, and never
    # mark candidates of the same `shot_id` as duplicates of each other.
    seen_hashes: list[tuple[str, str, int]] = []
    for peer in dedup_peers or []:
        p_oid = str(peer.get("output_id") or "")
        p_sid = str(peer.get("shot_id") or "")
        p_path = Path(str(peer.get("abs_path") or ""))
        if not p_path.is_file():
            continue
        try:
            rgb_pil, _ = _load_bgr(p_path)
            seen_hashes.append((p_oid, p_sid, compute_dhash(rgb_pil)))
        except Exception:
            continue
    ordered_hashes = sorted(cand_hashes, key=lambda item: (not item[3], item[0]))
    for idx, out_id, shot_id, _is_sel, dh in ordered_hashes:
        dup_of: str | None = None
        for prev_id, prev_shot_id, prev_hash in seen_hashes:
            if shot_id and prev_shot_id and shot_id == prev_shot_id:
                continue
            if hamming_distance(dh, prev_hash) <= dup_hamming_threshold:
                dup_of = prev_id
                break
        if dup_of is not None:
            results[idx]["duplicate_of"] = dup_of
        else:
            seen_hashes.append((out_id, shot_id, dh))

    return {
        "ok": True,
        "engine": engine,
        "hero_faces_detected": len(hero_embeddings),
        "warnings": warnings,
        "results": results,
    }
