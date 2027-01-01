"""Worker adapter for generalized `+LoRA` training (`ModelAdapter::LoraTrain`)."""

from __future__ import annotations

import json
import os
import struct
from pathlib import Path
from typing import Any, Callable

from ..lora_train import detect_trainer_family, get_trainer_module
from ..lora_train.dataset import effective_trigger_phrase


def load_pipeline(model_id: str, system: dict[str, Any], tuning: dict[str, Any]) -> Any:
    """LoRA training manages its own 3-phase VAE -> TextEncoder -> Transformer VRAM lifecycle
    inside `run_item`, so `load_pipeline` returns a lightweight descriptor (no stale inference
    pipeline is ever held across training runs)."""
    family = detect_trainer_family(model_id)
    return {"model_id": model_id, "family": family}


def _write_mock_safetensors(out_path: Path, model_id: str, lora_cfg: dict[str, Any], steps: int) -> Path:
    """Writes a minimal valid `.safetensors` binary with real metadata headers (zero torch required)
    for deterministic CI/integration tests using `mock/*` base models."""
    rank = int(lora_cfg.get("rank") or 16)
    alpha = int(lora_cfg.get("alpha") or rank)
    phrase = effective_trigger_phrase(lora_cfg)
    meta: dict[str, str] = {
        "format": "pt",
        "lora_adapter_metadata": json.dumps(
            {"transformer.lora_alpha": alpha, "transformer.r": rank},
            indent=2,
            sort_keys=True,
        ),
        "base_model": model_id,
        "ss_base_model_version": model_id,
        "modelspec.architecture": "flux2-klein-9b",
        "ss_network_dim": str(rank),
        "ss_network_alpha": str(alpha),
        "ligma.preset": str(lora_cfg.get("preset") or "character"),
        "ligma.steps": str(steps),
        "ligma.final_loss": "0.04200",
    }
    if phrase:
        meta["trigger_word"] = phrase
        meta["modelspec.trigger_phrase"] = phrase
        meta["ss_trigger_word"] = phrase
    raw_sec = lora_cfg.get("secondary_triggers")
    if isinstance(raw_sec, list):
        sec_clean = [str(s).strip() for s in raw_sec if isinstance(s, str) and str(s).strip()]
        if sec_clean:
            meta["ligma.secondary_triggers"] = json.dumps(sec_clean, ensure_ascii=False)

    # Two tiny 4-byte F32 tensors (`lora_A` + `lora_B`) so header & tensor scanner recognize it as a LoRA.
    header_obj = {
        "__metadata__": meta,
        "transformer.transformer_blocks.0.attn.to_q.lora_A.weight": {
            "dtype": "F32",
            "shape": [1, 1],
            "data_offsets": [0, 4],
        },
        "transformer.transformer_blocks.0.attn.to_q.lora_B.weight": {
            "dtype": "F32",
            "shape": [1, 1],
            "data_offsets": [4, 8],
        },
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    payload = struct.pack("<Q", len(header_bytes)) + header_bytes + b"\x00" * 8
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    tmp_path.write_bytes(payload)
    os.replace(str(tmp_path), str(out_path))
    return out_path


def run_item(
    pipe: Any,
    project_root: Path,
    item: dict[str, Any],
    resolved_inputs: list[dict[str, Any]],
    system: dict[str, Any],
    is_cancelled: Callable[[], bool],
    on_progress: Callable[[int, int, str], None],
) -> Path:
    model_id = str(item.get("model_id") or "")
    family = detect_trainer_family(model_id)
    if family == "mock":
        tuning = dict(item.get("tuning") or {})
        lora_cfg = dict(tuning.get("lora_train") or {})
        steps = max(1, min(10, int(lora_cfg.get("steps") or 4)))
        for s in range(1, steps + 1):
            if is_cancelled():
                from ..common import CancelledError

                raise CancelledError("cancelled during mock LoRA training")
            on_progress(s, steps, f"Mock LoRA step {s}/{steps} · loss {0.1 / s:.4f}")
        out_path = project_root / str(item["output_path"])
        return _write_mock_safetensors(out_path, model_id, lora_cfg, steps)

    trainer = get_trainer_module(model_id)
    return trainer.train_lora(
        project_root=project_root,
        item=item,
        resolved_inputs=resolved_inputs,
        system=system,
        is_cancelled=is_cancelled,
        on_progress=on_progress,
    )
