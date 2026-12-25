"""Small-face detail polish pass for wide & full-body Character Dataset shots.

Reuses ligma's existing OpenCV YuNet 5-point detector + Spandrel CodeFormer/GFPGAN v1.4
(`worker/postprocess/face_restore.py`) to crisp up small (<140 px) faces before LoRA training.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..common import cleanup_gpu, pick_device, pick_dtype


def polish_small_faces(
    project_root: Path,
    candidates: list[dict[str, Any]],
    *,
    system: dict[str, Any] | None = None,
    max_face_px: int = 140,
    engine: str = "codeformer",
    fidelity: float = 0.78,
) -> dict[str, Any]:
    """Restores small faces (`0 < face_px < max_face_px`) on candidate images, writing atomic
    `<stem>_polished.png` copies next to each polished candidate."""
    import numpy as np
    import torch
    from PIL import Image, ImageOps

    from ..postprocess.face_restore import FaceRestorer
    from ..postprocess.models import load_spandrel_model, resolve_weight_file

    warnings: list[str] = []
    if not candidates:
        return {"ok": True, "polished": [], "skipped": 0, "warnings": []}

    sys_cfg = dict(system or {})
    device = pick_device(torch, sys_cfg)
    dtype = pick_dtype(torch, sys_cfg, device)
    if device == "mps" and dtype == torch.bfloat16:
        dtype = torch.float16

    try:
        yunet_path = resolve_weight_file("yunet")
    except Exception as exc:
        return {"ok": False, "error": f"YuNet face detector unavailable: {exc}", "polished": [], "skipped": 0, "warnings": []}

    chosen_engine = engine.lower() if engine.lower() in ("codeformer", "gfpgan_v14") else "codeformer"
    weight_path = None
    for cand_eng in (chosen_engine, "gfpgan_v14" if chosen_engine == "codeformer" else "codeformer"):
        try:
            weight_path = resolve_weight_file(cand_eng)
            chosen_engine = cand_eng
            break
        except Exception as exc:
            warnings.append(f"{cand_eng} weights unavailable: {exc}")
    if weight_path is None:
        return {
            "ok": False,
            "error": "Neither CodeFormer nor GFPGAN v1.4 face restoration weights could be loaded.",
            "polished": [],
            "skipped": 0,
            "warnings": warnings,
        }

    model_desc, effective_dtype = load_spandrel_model(
        weight_path, device=device, half_precision=(dtype != torch.float32)
    )
    restorer = None
    polished: list[dict[str, Any]] = []
    skipped = 0
    try:
        restorer = FaceRestorer(
            model_desc,
            yunet_path,
            device=device,
            dtype=effective_dtype,
            engine=chosen_engine,
            fidelity=fidelity,
            blend_strength=0.80,
            temporal_smoothing=False,
            min_face_px=24,
        )
        for entry in candidates:
            out_id = str(entry.get("output_id") or "")
            abs_path = Path(str(entry.get("abs_path") or ""))
            known_px = int(entry.get("face_px") or 0)
            if not abs_path.is_file():
                skipped += 1
                continue
            if known_px >= max_face_px or (0 < known_px < 24):
                skipped += 1
                continue

            with Image.open(abs_path) as raw:
                rgb_pil = ImageOps.exif_transpose(raw).convert("RGB")
                rgb_pil.load()
            rgb_arr = np.asarray(rgb_pil)

            # Double-check largest face size if caller didn't supply `face_px`.
            if known_px == 0:
                import cv2

                h, w = rgb_arr.shape[:2]
                restorer._detector.setInputSize((w, h))
                _, faces = restorer._detector.detect(cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR))
                if faces is None or len(faces) == 0:
                    skipped += 1
                    continue
                best = max(faces, key=lambda f: float(f[2]) * float(f[3]))
                known_px = int(min(float(best[2]), float(best[3])))
                if known_px >= max_face_px or known_px < 24:
                    skipped += 1
                    continue

            restored_arr = restorer.restore_frame(rgb_arr)
            # Skip writing a duplicate file if the restorer left the image unmodified (e.g.
            # detector score below FaceRestorer's confidence threshold).
            if restored_arr is rgb_arr or np.array_equal(restored_arr, rgb_arr):
                skipped += 1
                continue

            if abs_path.stem.endswith("_polished"):
                dest = abs_path.with_suffix(".png")
            else:
                dest = abs_path.with_name(f"{abs_path.stem}_polished.png")
            tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
            try:
                Image.fromarray(restored_arr).save(tmp, format="PNG")
                os.replace(tmp, dest)
            finally:
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
            rel = str(dest.resolve().relative_to(project_root.resolve())).replace("\\", "/")
            polished.append(
                {
                    "output_id": out_id,
                    "new_rel_path": rel,
                    "face_px": known_px,
                    "engine": chosen_engine,
                }
            )
    finally:
        del restorer, model_desc
        cleanup_gpu()

    return {
        "ok": True,
        "engine": chosen_engine,
        "polished": polished,
        "skipped": skipped,
        "warnings": warnings,
    }
