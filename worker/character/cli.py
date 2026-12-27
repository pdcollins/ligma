"""Lightweight standalone JSON-over-stdio CLI for Character Consistency scoring and 2x2 splitting.

Invoked off the Rune UI thread by Rust (`src/character_score.rs`) so CPU-only identity scoring
never blocks or unloads an active GPU diffusion worker pipeline.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

# Ensure repo root is importable when invoked as `python -m worker.character.cli`
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from worker.character.face_polish import polish_small_faces
from worker.character.identity import score_candidates
from worker.character.sheet_split import split_turnaround_2x2
from worker.common import configure_cuda_env, emit_event, init_protocol_stdout, opt_float, opt_int
from worker.postprocess.models import resolve_safe_project_file


def _handle_request(req: dict[str, Any]) -> dict[str, Any]:
    op = str(req.get("op") or "").strip().lower()
    project_root = Path(str(req.get("project_root") or "")).resolve()
    if not project_root.is_dir():
        return {"ok": False, "error": f"Project root does not exist: {project_root}"}

    if op == "score":
        hero_rels = list(req.get("hero_paths") or [])
        hero_paths = [resolve_safe_project_file(project_root, str(r)) for r in hero_rels if str(r).strip()]
        raw_anchors = list(req.get("anchor_refs") or [])
        anchor_refs: list[dict[str, Any]] = []
        for entry in raw_anchors:
            if not isinstance(entry, dict):
                continue
            rel = str(entry.get("rel_path") or "").strip()
            if not rel:
                continue
            abs_p = resolve_safe_project_file(project_root, rel)
            anchor_refs.append({"output_id": str(entry.get("output_id") or ""), "abs_path": str(abs_p)})
        raw_cands = list(req.get("candidates") or [])
        cands: list[dict[str, Any]] = []
        for entry in raw_cands:
            if not isinstance(entry, dict):
                continue
            rel = str(entry.get("rel_path") or "").strip()
            if not rel:
                continue
            abs_p = resolve_safe_project_file(project_root, rel)
            cands.append(
                {
                    "output_id": str(entry.get("output_id") or ""),
                    "abs_path": str(abs_p),
                    "shot_id": str(entry.get("shot_id") or ""),
                    "stage": str(entry.get("stage") or ""),
                    "selected": bool(entry.get("selected", False)),
                }
            )
        raw_peers = list(req.get("dedup_peers") or [])
        dedup_peers: list[dict[str, Any]] = []
        for entry in raw_peers:
            if not isinstance(entry, dict):
                continue
            rel = str(entry.get("rel_path") or "").strip()
            if not rel:
                continue
            abs_p = resolve_safe_project_file(project_root, rel)
            dedup_peers.append(
                {
                    "output_id": str(entry.get("output_id") or ""),
                    "shot_id": str(entry.get("shot_id") or ""),
                    "abs_path": str(abs_p),
                }
            )
        return score_candidates(
            hero_paths=hero_paths,
            anchor_refs=anchor_refs,
            candidates=cands,
            dedup_peers=dedup_peers,
            offline=bool(req.get("offline", False)),
            prefer_arcface=bool(req.get("prefer_arcface", False)),
            dup_hamming_threshold=int(req.get("dup_hamming_threshold", 6)),
        )

    if op == "polish_faces":
        sys_cfg = dict(req.get("system") or {})
        configure_cuda_env(sys_cfg)
        raw_cands = list(req.get("candidates") or [])
        cands: list[dict[str, Any]] = []
        for entry in raw_cands:
            if not isinstance(entry, dict):
                continue
            rel = str(entry.get("rel_path") or "").strip()
            if not rel:
                continue
            abs_p = resolve_safe_project_file(project_root, rel)
            cands.append(
                {
                    "output_id": str(entry.get("output_id") or ""),
                    "abs_path": str(abs_p),
                    "face_px": opt_int(entry, "face_px", 0),
                }
            )
        return polish_small_faces(
            project_root=project_root,
            candidates=cands,
            system=sys_cfg,
            max_face_px=opt_int(req, "max_face_px", 140),
            engine=str(req.get("engine") or "codeformer"),
            fidelity=opt_float(req, "fidelity", 0.78),
        )

    if op == "split_2x2":
        sheet_rel = str(req.get("sheet_rel_path") or "").strip()
        out_dir_rel = str(req.get("out_dir_rel") or "outputs").strip()
        stem_prefix = str(req.get("stem_prefix") or "turnaround").strip()
        sheet_abs = resolve_safe_project_file(project_root, sheet_rel)
        out_dir_abs = resolve_safe_project_file(project_root, out_dir_rel)
        panels = split_turnaround_2x2(sheet_abs, out_dir_abs, stem_prefix)
        out_panels = []
        for p in panels:
            rel = str(Path(p["path"]).resolve().relative_to(project_root)).replace("\\", "/")
            out_panels.append(
                {
                    "shot_id": p["shot_id"],
                    "rel_path": rel,
                    "width": p["width"],
                    "height": p["height"],
                }
            )
        return {"ok": True, "panels": out_panels}

    return {"ok": False, "error": f"Unknown character CLI op: `{op}`"}


def main() -> int:
    # Isolate fd 1 / sys.stdout -> stderr so third-party prints, tqdm bars, or C++ logs
    # from OpenCV/ONNXRuntime/torch/HF never corrupt the JSON response read by Rust.
    init_protocol_stdout()
    try:
        raw = sys.stdin.read()
        req = json.loads(raw) if raw.strip() else {}
        resp = _handle_request(req)
    except Exception as exc:
        resp = {"ok": False, "error": str(exc)}
    emit_event(resp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
