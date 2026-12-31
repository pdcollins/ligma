"""Shared utilities for the ligma local Python diffusion worker.

This module is a backwards-compatible re-export facade over `worker/core/`.
Note: call `configure_cuda_env(system)` before importing `torch` so
`PYTORCH_CUDA_ALLOC_CONF` takes effect on process startup.
"""

from __future__ import annotations

from .core import *  # noqa: F401, F403
from .core.audio import (  # noqa: F401
    atomic_temp_path,
    build_mux_command,
    export_to_video_atomic,
    load_reference_audio,
    mux_video_and_audio,
    probe_video_metadata,
    resolve_audio_negative_prompt,
    resolve_audio_prompt_text,
    resolve_ffmpeg_bin,
    resolve_ffprobe_bin,
    resolve_standalone_audio_context,
    run_standalone_audio_item,
    save_wav,
    target_audio_duration,
)
from .core.device import (  # noqa: F401
    _LigmaMpsExecutionHook,
    _MPS_STAGE_COMPONENT_NAMES,
    _move_tensors_to_device,
    _trim_process_heap,
    apply_offload,
    apply_vae_memory_opts,
    attach_transformer_step_hooks,
    cleanup_gpu,
    configure_cuda_env,
    configure_torch_runtime,
    cuda_device_index,
    detect_host_ram_bytes,
    enable_mps_staged_offload,
    evict_module_to_meta,
    install_torch_jit_script_shim,
    is_cuda_device,
    make_step_callback,
    materialize_staged_component,
    pick_device,
    pick_dtype,
    release_pipeline_hooks,
    resolve_bnb_nf4,
    resolve_optimal_memory_fraction,
    run_modular_pipeline_staged,
    seed_all_devices,
    should_use_disk_staged_unload,
    staged_from_pretrained,
    switch_pipeline_class,
)
from .core.lora import (  # noqa: F401
    _bake_and_unload_active_adapters,
    _find_lora_snapshot_dir,
    _has_parameter_dict_peft_layers,
    _is_lokr_safetensors,
    _is_pipeline_quantized,
    _is_safe_rel_subpath,
    _iter_lora_loadable_components,
    _pick_weight_file_in_dir,
    maybe_load_ip_adapter,
    maybe_load_lora,
    normalize_lora_configs,
    read_safetensors_trigger_word,
    resolve_lora_source,
)
from .core.media import (  # noqa: F401
    _VIDEO_EXTENSIONS,
    apply_classic_scheduler,
    inputs_by_role,
    load_image_or_video_frame,
    load_reference_image,
    maybe_resize_output,
    resolve_gguf_source,
    save_generated_images,
    to_uint8_pil,
    trim_audio_leading_frame,
)
from .core.prompts import (  # noqa: F401
    active_lora_triggers,
    inject_lora_triggers,
    resolve_prompt_text,
)
from .core.protocol import (  # noqa: F401
    CancelledError,
    attach_stage_status_hooks,
    emit_active_status,
    emit_event,
    init_protocol_stdout,
    opt_float,
    opt_int,
    set_active_status_job_id,
)
from .core.subprocess_utils import (  # noqa: F401
    NO_WINDOW_FLAGS,
    StderrDrain,
    filter_kwargs,
    run_cancellable_subprocess,
)
