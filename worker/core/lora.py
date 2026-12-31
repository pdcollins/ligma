"""Multi-LoRA / LoKr resolution, safetensors trigger metadata, and IP-Adapter loading."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

def maybe_load_ip_adapter(
    pipe: Any,
    tuning: dict[str, Any],
    *,
    default_repo: str,
    default_subfolder: str | None = None,
    default_weight_name: str | None = None,
    default_image_encoder: str | None = None,
) -> bool:
    """Optionally attaches a Diffusers IP-Adapter (e.g. SDXL IP-Adapter-Plus-Face or FLUX.1
    IP-Adapter) when `tuning['extra']['ip_adapter_enabled']` is truthy or `ip_adapter_repo` is set.
    Must be called BEFORE `apply_offload(...)`. Returns True when active on `pipe`."""
    extra = tuning.get("extra") if isinstance(tuning.get("extra"), dict) else {}
    enabled = bool(extra.get("ip_adapter_enabled", False))
    custom_repo = str(extra.get("ip_adapter_repo") or "").strip()
    if not enabled and not custom_repo:
        pipe._ligma_ip_adapter_active = False
        return False

    repo = custom_repo or default_repo
    if custom_repo:
        subfolder = (
            str(extra.get("ip_adapter_subfolder")).strip()
            if extra.get("ip_adapter_subfolder") is not None
            else None
        )
        weight_name = str(extra.get("ip_adapter_weight_name") or "").strip() or None
    else:
        subfolder = (
            str(extra.get("ip_adapter_subfolder")).strip()
            if extra.get("ip_adapter_subfolder") is not None
            else default_subfolder
        )
        weight_name = str(extra.get("ip_adapter_weight_name") or "").strip() or default_weight_name
    custom_image_encoder = str(extra.get("ip_adapter_image_encoder") or "").strip()
    image_encoder = custom_image_encoder or (None if custom_repo else default_image_encoder)

    if not hasattr(pipe, "load_ip_adapter"):
        sys.stderr.write(
            f"[ligma-worker] note: pipeline `{type(pipe).__name__}` does not support load_ip_adapter; falling back to standard img2img.\n"
        )
        pipe._ligma_ip_adapter_active = False
        return False

    try:
        import inspect

        raw_scale = extra.get("ip_adapter_scale")
        scale = float(0.65 if raw_scale is None else raw_scale)
        scale = max(0.0, min(1.5, scale))

        kwargs: dict[str, Any] = {}
        if subfolder:
            kwargs["subfolder"] = subfolder
        if weight_name:
            kwargs["weight_name"] = weight_name

        # FLUX.1 `FluxPipeline.load_ip_adapter` uses `image_encoder_pretrained_model_name_or_path`
        # + `image_encoder_dtype`, whereas SDXL/SD1.5 `IPAdapterMixin` uses `image_encoder_folder`.
        try:
            sig_params = set(inspect.signature(pipe.load_ip_adapter).parameters.keys())
        except (TypeError, ValueError):
            sig_params = set()
        if image_encoder:
            if "image_encoder_pretrained_model_name_or_path" in sig_params:
                kwargs["image_encoder_pretrained_model_name_or_path"] = image_encoder
                pipe_dtype = getattr(pipe, "dtype", None)
                if "image_encoder_dtype" in sig_params and pipe_dtype is not None:
                    kwargs["image_encoder_dtype"] = pipe_dtype
            else:
                kwargs["image_encoder_folder"] = image_encoder

        if getattr(pipe, "_ligma_staged_specs", None):
            from .device import materialize_staged_component

            for cname in ("transformer", "unet", "image_encoder"):
                if getattr(pipe, cname, None) is not None:
                    materialize_staged_component(pipe, cname, mark_dirty=True)
        pipe.load_ip_adapter(repo, **kwargs)
        if hasattr(pipe, "set_ip_adapter_scale"):
            pipe.set_ip_adapter_scale(scale)
        pipe._ligma_ip_adapter_active = True
        sys.stderr.write(
            f"[ligma-worker] loaded IP-Adapter `{repo}` (weight={weight_name}, scale={scale:.2f})\n"
        )
        return True
    except Exception as exc:
        sys.stderr.write(
            f"[ligma-worker] warning: failed loading IP-Adapter `{repo}` ({exc}); falling back to img2img.\n"
        )
        pipe._ligma_ip_adapter_active = False
        return False


def normalize_lora_configs(tuning: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalizes structured `tuning['loras']` (with fallback to legacy `tuning['lora_weights']`)
    into a clean list of `{repo_id, weight_name, scale, target}` dicts."""
    raw_list = tuning.get("loras")
    out: list[dict[str, Any]] = []
    if isinstance(raw_list, list):
        for entry in raw_list:
            if isinstance(entry, str):
                repo = entry.strip()
                if repo:
                    out.append({"repo_id": repo, "weight_name": None, "scale": 1.0, "target": None})
            elif isinstance(entry, dict):
                repo = str(entry.get("repo_id") or "").strip()
                if not repo:
                    continue
                wn = entry.get("weight_name")
                weight_name = str(wn).strip() if isinstance(wn, str) and wn.strip() else None
                raw_scale = entry.get("scale")
                scale = 1.0 if raw_scale is None else float(raw_scale)
                tgt = entry.get("target")
                target = str(tgt).strip() if isinstance(tgt, str) and tgt.strip() else None
                out.append(
                    {
                        "repo_id": repo,
                        "weight_name": weight_name,
                        "scale": scale,
                        "target": target,
                    }
                )
    if out:
        return out
    legacy = tuning.get("lora_weights")
    if isinstance(legacy, str) and legacy.strip():
        return [{"repo_id": legacy.strip(), "weight_name": None, "scale": 1.0, "target": None}]
    return []


def _is_safe_rel_subpath(rel: str) -> bool:
    if not rel or "\x00" in rel or "\\" in rel:
        return False
    p = Path(rel)
    if p.is_absolute():
        return False
    return all(part not in ("..", "") for part in p.parts)


def _find_lora_snapshot_dir(repo_id: str) -> Path | None:
    """Locates the newest local HF hub snapshot directory for `repo_id`, if cached."""
    trimmed = repo_id.strip()
    if (
        "/" not in trimmed
        or trimmed.startswith("/")
        or trimmed.endswith("/")
        or ".." in trimmed
        or "\\" in trimmed
        or "\x00" in trimmed
    ):
        return None
    hf_home_env = os.environ.get("HF_HOME")
    if hf_home_env:
        hub_dir = Path(hf_home_env) / "hub"
    else:
        hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    snaps_dir = hub_dir / f"models--{trimmed.replace('/', '--')}" / "snapshots"
    if not snaps_dir.is_dir():
        return None
    candidates = [p for p in snaps_dir.iterdir() if p.is_dir()]
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def _pick_weight_file_in_dir(root: Path, requested: str | None) -> str | None:
    if requested:
        if not _is_safe_rel_subpath(requested):
            raise ValueError(f"Unsafe LoRA weight_name path: `{requested}`")
        return requested
    default_name = "pytorch_lora_weights.safetensors"
    if (root / default_name).exists():
        return default_name
    safetensors: list[str] = []
    bins: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(root)).replace("\\", "/")
        low = rel.lower()
        if low.endswith(".safetensors"):
            safetensors.append(rel)
        elif low.endswith(".bin") or low.endswith(".pt"):
            bins.append(rel)
    if safetensors:
        return safetensors[0]
    if bins:
        return bins[0]
    return None


def read_safetensors_trigger_word(path: Path) -> str | None:
    """Fast header-only read of the trigger phrase stored in a `.safetensors` LoRA file."""
    import struct

    if not path.is_file() or path.suffix.lower() != ".safetensors":
        return None
    try:
        with path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) != 8:
                return None
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > 2 * 1024 * 1024:
                return None
            header = json.loads(f.read(header_len).decode("utf-8"))
        meta = header.get("__metadata__")
        if isinstance(meta, dict):
            for key in (
                "trigger_word",
                "modelspec.trigger_phrase",
                "ss_trigger_word",
                "instance_prompt",
                "trigger_words",
            ):
                val = meta.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    except Exception:
        return None
    return None


def resolve_lora_source(
    repo_id: str,
    weight_name: str | None = None,
    project_root: Path | None = None,
) -> tuple[str, str | None]:
    """Resolves a LoRA repo ID, absolute path, or project-relative `.safetensors` path into
    `(source_dir_or_repo, weight_name)`. Auto-detects non-default `.safetensors` filenames inside
    cached HF snapshots so `diffusers.load_lora_weights` never fails when a repo omits
    `pytorch_lora_weights.safetensors`."""
    direct = Path(repo_id)
    if direct.is_file():
        return str(direct.parent), direct.name
    if direct.is_dir():
        picked = _pick_weight_file_in_dir(direct, weight_name)
        return str(direct), picked
    if project_root is not None and _is_safe_rel_subpath(repo_id):
        rel_candidate = project_root / repo_id
        if rel_candidate.is_file():
            return str(rel_candidate.parent), rel_candidate.name
        if rel_candidate.is_dir():
            picked = _pick_weight_file_in_dir(rel_candidate, weight_name)
            return str(rel_candidate), picked
    snap = _find_lora_snapshot_dir(repo_id)
    if snap is not None:
        picked = _pick_weight_file_in_dir(snap, weight_name)
        return str(snap), picked
    return repo_id, weight_name


def _is_lokr_safetensors(source: str, weight_name: str | None) -> bool:
    """Fast header-only check returning True when a local `.safetensors` file contains LoKr keys
    (e.g. BFL Flux2 LoKr checkpoints that target fused QKV projections `to_qkv` / `to_added_qkv`)."""
    import struct

    candidate: Path | None = None
    src_path = Path(source)
    if src_path.is_file():
        candidate = src_path
    elif src_path.is_dir():
        if weight_name and _is_safe_rel_subpath(weight_name) and (src_path / weight_name).is_file():
            candidate = src_path / weight_name
        elif (src_path / "pytorch_lora_weights.safetensors").is_file():
            candidate = src_path / "pytorch_lora_weights.safetensors"
    if candidate is None or candidate.suffix.lower() != ".safetensors":
        return False
    try:
        with candidate.open("rb") as fh:
            raw_len = fh.read(8)
            if len(raw_len) < 8:
                return False
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or header_len > 2 * 1024 * 1024:
                return False
            header = json.loads(fh.read(header_len).decode("utf-8"))
        if not isinstance(header, dict):
            return False
        for key in header:
            if key == "__metadata__":
                continue
            if ".lokr_" in key or "lokr_w" in key:
                return True
    except Exception:
        return False
    return False


def _iter_lora_loadable_components(pipe: Any) -> list[tuple[str, Any]]:
    names = getattr(pipe, "_lora_loadable_modules", None)
    if names:
        out: list[tuple[str, Any]] = []
        for name in names:
            comp = getattr(pipe, name, None)
            if comp is not None:
                out.append((str(name), comp))
        return out
    out = []
    for name in ("transformer", "transformer_2", "unet", "text_encoder", "text_encoder_2", "connectors"):
        comp = getattr(pipe, name, None)
        if comp is not None:
            out.append((name, comp))
    return out


def _is_pipeline_quantized(pipe: Any, tuning: dict[str, Any], system: dict[str, Any] | None) -> bool:
    if str((system or {}).get("quantization", "none")).lower() != "none":
        return True
    if tuning.get("gguf_file"):
        return True
    for _, comp in _iter_lora_loadable_components(pipe):
        if getattr(comp, "is_quantized", False):
            return True
        if hasattr(comp, "parameters"):
            try:
                for idx, param in enumerate(comp.parameters()):
                    cls_name = type(param).__name__.lower()
                    if "gguf" in cls_name or "4bit" in cls_name or "8bit" in cls_name:
                        return True
                    if idx >= 16:
                        break
            except Exception:
                pass
    return False


def _has_parameter_dict_peft_layers(pipe: Any) -> bool:
    """Returns True when any loaded PEFT adapter stores weights directly inside an `nn.ParameterDict`
    (e.g. `LoKrLayer`, `LoHaLayer`, `OFTLayer`). Because `nn.ParameterDict.__getitem__` bypasses
    `Module.forward()`, `accelerate.cpu_offload` (`sequential_cpu`) leaves those tensors on `meta`
    device — causing `F.linear(cuda, meta)` to read uninitialized GPU memory / `NaN` (all-black
    outputs) — and `enable_group_offload(leaf_level)` leaves them on CPU (device mismatch crash)."""
    for _, comp in _iter_lora_loadable_components(pipe):
        if not hasattr(comp, "modules"):
            continue
        try:
            for mod in comp.modules():
                if not hasattr(mod, "base_layer"):
                    continue
                if any(hasattr(mod, attr) for attr in ("lokr_w1", "lokr_w2", "hada_w1_a", "oft_R")):
                    return True
                for child in mod.children():
                    if type(child).__name__ == "ParameterDict" and len(child) > 0:
                        return True
        except Exception:
            continue
    return False


def _bake_and_unload_active_adapters(
    pipe: Any,
    adapter_names: list[str],
    adapter_scales: list[float],
    *,
    safe_fusing: bool = True,
) -> None:
    """Merges currently loaded PEFT adapters into base weights at their exact `adapter_scales`
    and unwraps the PEFT layers back to plain `nn.Linear`/`nn.Conv` modules.
    Required both before loading fused-QKV LoKr checkpoints on top of unfused LoRAs AND before
    `apply_offload()` whenever `ParameterDict`-backed adapters (like LoKr) are loaded."""
    if not adapter_names:
        return
    if hasattr(pipe, "set_adapters"):
        pipe.set_adapters(list(adapter_names), adapter_weights=list(adapter_scales))

    loadable_names = [
        name
        for name, _ in _iter_lora_loadable_components(pipe)
        if name in set(getattr(pipe, "_lora_loadable_modules", ()))
    ]
    attempts: list[dict[str, Any]] = []
    if loadable_names:
        attempts.append(
            {
                "components": loadable_names,
                "lora_scale": 1.0,
                "safe_fusing": safe_fusing,
                "adapter_names": list(adapter_names),
            }
        )
    attempts.append(
        {"lora_scale": 1.0, "safe_fusing": safe_fusing, "adapter_names": list(adapter_names)}
    )
    attempts.append({"lora_scale": 1.0, "adapter_names": list(adapter_names)})
    attempts.append({"lora_scale": 1.0})

    last_type_err: TypeError | None = None
    for kwargs in attempts:
        try:
            pipe.fuse_lora(**kwargs)
            last_type_err = None
            break
        except TypeError as exc:
            last_type_err = exc
    if last_type_err is not None:
        raise last_type_err

    pipe.unload_lora_weights()


def maybe_load_lora(
    pipe: Any,
    tuning: dict[str, Any],
    system: dict[str, Any] | None = None,
    *,
    fuse_if_unquantized: bool = False,
) -> None:
    """Loads one or more LoRA/LoKr adapters onto `pipe` (supporting multi-LoRA stacking,
    mixed LoRA + fused-QKV LoKr stacking via automatic weight baking, custom `.safetensors`
    `weight_name`, per-LoRA `scale`, and Wan 2.2 dual-transformer routing).
    Automatically bakes & unloads `ParameterDict`-backed adapters (like LoKr) on unquantized
    pipelines before `apply_offload` so `sequential_cpu` (`meta`-device bug) and `group_leaf`
    (CPU/CUDA mismatch) work with exact bit-for-bit parity."""
    loras = normalize_lora_configs(tuning)
    if not loras:
        return
    if not hasattr(pipe, "load_lora_weights"):
        raise RuntimeError(
            f"Pipeline `{type(pipe).__name__}` does not support Diffusers LoRA loading."
        )

    if getattr(pipe, "_ligma_staged_specs", None):
        from .device import materialize_staged_component

        for cname, _ in _iter_lora_loadable_components(pipe):
            materialize_staged_component(pipe, cname, mark_dirty=True)

    is_quantized = _is_pipeline_quantized(pipe, tuning, system)
    has_transformer_2 = getattr(pipe, "transformer_2", None) is not None
    used_transformer_2 = False

    # Pre-resolve sources and detect LoKr checkpoints. When stacking standard unfused-QKV LoRAs
    # alongside BFL fused-QKV LoKrs (e.g. on FLUX.2-klein), load and bake unfused LoRAs into the
    # base linear weights FIRST so `fuse_qkv_projections()` concatenates the LoRA-adapted Q/K/V
    # weights cleanly before loading LoKr adapters on top (order-independent linear sum!).
    proj_root_raw = (system or {}).get("_project_root")
    proj_root = Path(str(proj_root_raw)) if proj_root_raw else None
    resolved_entries: list[tuple[dict[str, Any], str, str | None, bool]] = []
    for entry in loras:
        source, weight_name = resolve_lora_source(
            entry["repo_id"], entry.get("weight_name"), project_root=proj_root
        )
        is_lokr = _is_lokr_safetensors(source, weight_name)
        resolved_entries.append((entry, source, weight_name, is_lokr))

    has_lokr = any(r[3] for r in resolved_entries)
    has_non_lokr = any(not r[3] for r in resolved_entries)
    if has_lokr and has_non_lokr:
        resolved_entries.sort(key=lambda r: (1 if r[3] else 0))

    adapter_names: list[str] = []
    adapter_scales: list[float] = []
    baked_non_lokr = False
    loaded_lokr = False

    for idx, (entry, source, weight_name, is_lokr) in enumerate(resolved_entries):
        # Transitioning from unfused LoRAs -> fused-QKV LoKr: bake prior LoRAs into base weights.
        if (
            is_lokr
            and adapter_names
            and not baked_non_lokr
            and not is_quantized
            and hasattr(pipe, "fuse_lora")
            and hasattr(pipe, "unload_lora_weights")
        ):
            _bake_and_unload_active_adapters(pipe, adapter_names, adapter_scales)
            adapter_names.clear()
            adapter_scales.clear()
            baked_non_lokr = True

        repo_id = entry["repo_id"]
        adapter_name = f"ligma_lora_{idx}"
        load_kwargs: dict[str, Any] = {"adapter_name": adapter_name}
        if weight_name:
            load_kwargs["weight_name"] = weight_name

        if has_transformer_2:
            target = (entry.get("target") or "").lower()
            hint = (weight_name or repo_id).lower()
            if target == "transformer_2" or (
                not target and ("low_noise" in hint or "low-noise" in hint)
            ):
                load_kwargs["load_into_transformer_2"] = True
                used_transformer_2 = True

        def _invoke_load(kwargs: dict[str, Any], _source: Any = source) -> str:
            try:
                pipe.load_lora_weights(_source, **kwargs)
                return str(kwargs.get("adapter_name", "default_0"))
            except TypeError:
                # Fallback for custom pipelines whose `load_lora_weights` doesn't accept `adapter_name`.
                fallback = dict(kwargs)
                fallback.pop("adapter_name", None)
                pipe.load_lora_weights(_source, **fallback)
                return "default_0"

        try:
            actual_name = _invoke_load(load_kwargs)
            if is_lokr:
                loaded_lokr = True
        except Exception as exc:
            msg = str(exc)
            if "peft" in msg.lower():
                raise RuntimeError(
                    "Loading LoRA adapters requires the `peft` package. "
                    "Open Settings -> Runtime Dependencies and click 'Install Required Dependencies'."
                ) from exc
            # Reactive fallback for remote/uncached LoKr checkpoints that hit the fused-QKV guard.
            if (
                "fused qkv" in msg.lower()
                and adapter_names
                and not is_quantized
                and hasattr(pipe, "fuse_lora")
                and hasattr(pipe, "unload_lora_weights")
            ):
                _bake_and_unload_active_adapters(pipe, adapter_names, adapter_scales)
                adapter_names.clear()
                adapter_scales.clear()
                baked_non_lokr = True
                actual_name = _invoke_load(load_kwargs)
                loaded_lokr = True
            else:
                raise

        adapter_names.append(actual_name)
        adapter_scales.append(float(entry.get("scale", 1.0)))

    # Always bake & unload `ParameterDict`-backed adapters (LoKr/LoHa/OFT) on unquantized pipelines
    # before `apply_offload()`: `sequential_cpu` moves `nn.ParameterDict` tensors to `meta` device
    # without firing hooks (producing NaN/black outputs) and `group_leaf` leaves them on CPU.
    has_param_dict_peft = loaded_lokr or _has_parameter_dict_peft_layers(pipe)
    if (
        has_param_dict_peft
        and adapter_names
        and not is_quantized
        and hasattr(pipe, "fuse_lora")
        and hasattr(pipe, "unload_lora_weights")
    ):
        _bake_and_unload_active_adapters(pipe, adapter_names, adapter_scales, safe_fusing=True)
        return

    if has_param_dict_peft and is_quantized:
        offload_mode = str((system or {}).get("offload_mode", "sequential_cpu")).lower()
        if offload_mode in ("sequential_cpu", "group_leaf"):
            sys.stderr.write(
                f"[ligma-worker] warning: LoKr/ParameterDict adapter loaded on a quantized model with "
                f"`offload_mode={offload_mode}`; switch offload mode to `model_cpu` or `none` if "
                f"outputs fail or turn black.\n"
            )

    if (
        fuse_if_unquantized
        and len(adapter_names) == 1
        and not is_quantized
        and not used_transformer_2
        and hasattr(pipe, "fuse_lora")
    ):
        try:
            pipe.fuse_lora(components=["transformer"], lora_scale=adapter_scales[0])
        except TypeError:
            pipe.fuse_lora(lora_scale=adapter_scales[0])
        return

    if hasattr(pipe, "set_adapters") and adapter_names:
        try:
            pipe.set_adapters(adapter_names, adapter_weights=adapter_scales)
        except Exception as exc:
            sys.stderr.write(f"[ligma-worker] set_adapters note: {exc}\n")

