"""Prompt text resolution and unquoted LoRA trigger word injection."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

def active_lora_triggers(tuning: dict[str, Any]) -> list[str]:
    """Returns deduplicated, unquoted trigger phrases from active LoRAs with `auto_apply_trigger`
    enabled plus any explicitly toggled `active_secondary_triggers`."""
    raw_list = tuning.get("loras")
    if not isinstance(raw_list, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for entry in raw_list:
        if not isinstance(entry, dict):
            continue
        if entry.get("auto_apply_trigger", True):
            raw_trig = entry.get("trigger_word")
            if isinstance(raw_trig, str):
                trig = raw_trig.strip()
                if trig and trig.lower() not in seen:
                    seen.add(trig.lower())
                    out.append(trig)
        raw_sec = entry.get("active_secondary_triggers")
        if isinstance(raw_sec, list):
            for s in raw_sec:
                if isinstance(s, str):
                    st = s.strip()
                    if st and st.lower() not in seen:
                        seen.add(st.lower())
                        out.append(st)
    return out


def inject_lora_triggers(prompt: str, triggers: list[str], is_ideogram_json: bool = False) -> str:
    """Prepends any missing unquoted LoRA trigger phrases (case-insensitive check) without
    duplicating user-placed triggers or breaking structured Ideogram JSON."""
    if not triggers:
        return prompt
    lower_prompt = prompt.lower()
    missing = [t for t in triggers if t.lower() not in lower_prompt]
    if not missing:
        return prompt
    prefix = ", ".join(missing)

    if is_ideogram_json or (prompt.startswith("{") and prompt.endswith("}")):
        try:
            parsed = json.loads(prompt)
            if isinstance(parsed, dict):
                target_key = (
                    "high_level_instruction"
                    if "high_level_instruction" in parsed
                    else "high_level_description"
                )
                if isinstance(parsed.get(target_key), str):
                    existing = parsed[target_key].strip()
                    parsed[target_key] = f"{prefix}, {existing}" if existing else prefix
                    return json.dumps(parsed, ensure_ascii=False)
        except (ValueError, TypeError):
            pass

    trimmed = prompt.strip()
    return f"{prefix}, {trimmed}" if trimmed else prefix


def resolve_prompt_text(project_root: Path, item: dict[str, Any]) -> str:
    tuning = item.get("tuning") if isinstance(item.get("tuning"), dict) else {}
    triggers = active_lora_triggers(tuning)
    prompt_format = str(item.get("prompt_format", "")).lower()
    is_ideogram_json = prompt_format == "ideogram_json"

    # Honor expanded prompt FIRST so `prompt_file` never clobbers LLM expansion output.
    if item.get("_using_expanded_prompt"):
        expanded = str(item.get("prompt", "")).strip()
        return inject_lora_triggers(expanded, triggers, is_ideogram_json=is_ideogram_json)

    prompt_file = item.get("prompt_file")
    if prompt_file:
        p = project_root / prompt_file
        if p.is_file():
            base = p.read_text(encoding="utf-8").strip()
        else:
            base = str(item.get("prompt", "")).strip()
    else:
        base = str(item.get("prompt", "")).strip()

    # Never prepend prose `"Reference 1: ..."` ahead of structured Ideogram JSON, CLIP-77
    # pipelines (`sd15`/`sdxl`), or pure surgical edit pipelines (`qwen_image_edit`, Kontext)
    # when prompt expansion is off (it corrupts JSON or truncates user prompt tokens).
    adapter = str(item.get("adapter", "")).lower()
    model_lower = str(item.get("model_id", "")).lower()
    if (
        is_ideogram_json
        or (base.startswith("{") and base.endswith("}"))
        or adapter in ("sd15", "sdxl", "qwen_image_edit")
        or (adapter == "flux1" and "kontext" in model_lower)
    ):
        return inject_lora_triggers(base, triggers, is_ideogram_json=is_ideogram_json)

    descs = item.get("input_descriptions") or []
    parts = [str(d).strip() for d in descs if isinstance(d, str) and str(d).strip()]
    if base:
        parts.append(base)
    combined = "\n\n".join(parts)
    return inject_lora_triggers(combined, triggers, is_ideogram_json=False)

