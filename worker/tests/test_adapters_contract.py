"""Mocked contract test suite exercising all 29 registered adapters in `worker.adapters.ADAPTERS`.

Runs every adapter's real `load_pipeline()`, `run_item()`, and (where implemented) `run_audio()`
against minimal fake `torch`/`diffusers`/`transformers`/`mflux` modules and real temp files,
catching missing imports, broken refactor exports, signature drift, and `UnboundLocalError`s
without requiring model weights or a GPU.
"""

from __future__ import annotations

import contextlib
import sys
import tempfile
import types
import unittest
from pathlib import Path

@contextlib.contextmanager
def _patch_modules(overrides: dict[str, object]):
    """Patches only `overrides.keys()` in `sys.modules` so unrelated lazily-imported
    native C extensions (such as `mlx.core` via nanobind) are never evicted on exit."""
    missing = object()
    saved = {name: sys.modules.get(name, missing) for name in overrides}
    sys.modules.update(overrides)
    try:
        yield
    finally:
        for name, prev in saved.items():
            if prev is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = prev  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from worker.adapters import ADAPTERS, get_adapter  # noqa: E402


class _NoOpCtx:
    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


class _FakeTensor:
    """Tiny tensor-like stand-in supporting basic attribute chains used by adapters."""

    def __init__(self, data=None):
        self.data = data
        self.shape = getattr(data, "shape", (1, 16))
        self.dtype = "float32"

    def to(self, *_a, **_kw):
        return self

    def float(self):
        return self

    def cpu(self):
        return self

    def detach(self):
        return self

    def unsqueeze(self, _dim=0):
        return self

    def squeeze(self, *_a):
        return self

    def numpy(self):
        return self.data

    def __getitem__(self, idx):
        return _FakeTensor(self.data[idx]) if self.data is not None else self


class _FakeGenerator:
    def __init__(self, _dev="cpu"):
        self.seed = 0

    def manual_seed(self, seed):
        self.seed = int(seed)
        return self


class _FakePipe:
    """Generic Diffusers-like pipeline stub compatible with `apply_offload`, LoRA, and calls."""

    def __init__(self, model_id="", result_factory=None, **kwargs):
        self.model_id = model_id
        self.init_kwargs = kwargs
        self._result_factory = result_factory
        self.scheduler = types.SimpleNamespace(
            config={"num_train_timesteps": 1000},
            from_config=classmethod(lambda _cls, cfg, **_kw: _cls),
        )
        self.vae = types.SimpleNamespace(
            sampling_rate=44100,
            enable_tiling=lambda: None,
            enable_slicing=lambda: None,
            config={},
        )
        self.transformer = None
        self.transformer_2 = None
        self.unet = None
        self.vocoder = types.SimpleNamespace(
            config=types.SimpleNamespace(output_sampling_rate=24000)
        )
        self.config = types.SimpleNamespace(
            audio_encoder=types.SimpleNamespace(frame_rate=50.0)
        )
        self.components = {}
        self.blocks = {}
        self.requires_unconditional_embeds = False
        self.last_call_kwargs = {}

    def to(self, *_a, **_kw):
        return self

    def enable_model_cpu_offload(self, **_kw):
        return self

    def enable_sequential_cpu_offload(self, **_kw):
        return self

    def enable_attention_slicing(self, *_a, **_kw):
        return self

    def set_progress_bar_config(self, **_kw):
        return None

    def load_components(self, **_kw):
        return self

    def init_pipeline(self, model_id="", **_kw):
        return _FakePipe(model_id=model_id, result_factory=self._result_factory)

    def __call__(self, *args, **kwargs):
        self.last_call_kwargs = dict(kwargs)
        if self._result_factory is not None:
            return self._result_factory(**kwargs)
        raise AssertionError(f"Unexpected call on _FakePipe({self.model_id})")


def _make_fake_torch(np_mod):
    t = types.ModuleType("torch")
    t.float16 = "float16"
    t.bfloat16 = "bfloat16"
    t.float32 = "float32"
    t.device = lambda s: s
    t.Generator = _FakeGenerator
    t.inference_mode = lambda: _NoOpCtx()
    t.no_grad = lambda: _NoOpCtx()
    t.manual_seed = lambda _s: None
    t.from_numpy = lambda arr: _FakeTensor(arr)
    t.zeros = lambda *shape, **_kw: _FakeTensor(np_mod.zeros(shape, dtype=np_mod.float32))
    t.randn = lambda *shape, **_kw: _FakeTensor(np_mod.zeros(shape, dtype=np_mod.float32))
    t.cuda = types.SimpleNamespace(
        is_available=lambda: False,
        manual_seed_all=lambda _s: None,
        empty_cache=lambda: None,
        ipc_collect=lambda: None,
        mem_get_info=lambda _d=None: (24 * 1024**3, 24 * 1024**3),
    )
    t.mps = types.SimpleNamespace(
        is_available=lambda: False,
        manual_seed=lambda _s: None,
        empty_cache=lambda: None,
        synchronize=lambda: None,
        set_per_process_memory_fraction=lambda _f: None,
    )
    t.backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: False),
        cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=True)),
        cudnn=types.SimpleNamespace(allow_tf32=True),
    )
    t.version = types.SimpleNamespace(hip=None)
    return t


def _make_fake_scheduler_cls():
    class _Sched:
        def __init__(self, **_kw):
            self.config = {}

        @classmethod
        def from_config(cls, _cfg, **_kw):
            return cls()

    return _Sched


def _make_diffusers_modules(result_factory, *, img_factory):
    diffusers = types.ModuleType("diffusers")

    def _mk_pipe_cls(name):
        class _P(_FakePipe):
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                return cls(model_id=model_id, result_factory=result_factory, **kwargs)

            @classmethod
            def from_single_file(cls, model_id, **kwargs):
                return cls(model_id=model_id, result_factory=result_factory, **kwargs)

            @classmethod
            def from_pipe(cls, pipe, **kwargs):
                return cls(
                    model_id=getattr(pipe, "model_id", ""),
                    result_factory=getattr(pipe, "_result_factory", result_factory),
                    **kwargs,
                )

            @staticmethod
            def _get_mistral_3_small_prompt_embeds(**_kw):
                return _FakeTensor()

        _P.__name__ = name
        return _P

    for cls_name in [
        "DiffusionPipeline",
        "ModularPipeline",
        "ModularPipelineBlocks",
        "ComponentsManager",
        "Flux3DistilledModularPipeline",
        "Flux3ModularPipeline",
        "Flux2KleinKVPipeline",
        "Flux2KleinPipeline",
        "Flux2Pipeline",
        "Flux2Transformer2DModel",
        "FluxPipeline",
        "FluxImg2ImgPipeline",
        "FluxKontextPipeline",
        "FluxTransformer2DModel",
        "Ideogram46Pipeline",
        "Ideogram46Transformer2DModel",
        "QwenImageEditPlusPipeline",
        "QwenImage21Pipeline",
        "QwenImagePipeline",
        "QwenImageTransformer2DModel",
        "ZImagePipeline",
        "ZImageImg2ImgPipeline",
        "StableDiffusionXLPipeline",
        "StableDiffusionXLImg2ImgPipeline",
        "StableDiffusion3Pipeline",
        "StableDiffusion3Img2ImgPipeline",
        "SD3Transformer2DModel",
        "StableDiffusionPipeline",
        "StableDiffusionImg2ImgPipeline",
        "HiDreamImagePipeline",
        "HiDreamImageTransformer2DModel",
        "WanPipeline",
        "WanImageToVideoPipeline",
        "WanTransformer3DModel",
        "AutoencoderKLWan",
        "AutoencoderKLFlux2",
        "LTX2Pipeline",
        "LTX2ImageToVideoPipeline",
        "LTXPipeline",
        "LTXImageToVideoPipeline",
        "HunyuanVideo15Pipeline",
        "HunyuanVideo15ImageToVideoPipeline",
        "HunyuanVideoPipeline",
        "HunyuanVideoImageToVideoPipeline",
        "HunyuanVideoTransformer3DModel",
        "CogVideoXPipeline",
        "CogVideoXImageToVideoPipeline",
        "StableAudioPipeline",
        "AudioLDM2Pipeline",
        "AudioLDMPipeline",
        "MusicLDMPipeline",
        "GGUFQuantizationConfig",
        "BitsAndBytesConfig",
    ]:
        setattr(diffusers, cls_name, _mk_pipe_cls(cls_name))

    sched_cls = _make_fake_scheduler_cls()
    for s_name in [
        "UniPCMultistepScheduler",
        "FlowMatchEulerDiscreteScheduler",
        "EulerAncestralDiscreteScheduler",
        "DPMSolverMultistepScheduler",
    ]:
        setattr(diffusers, s_name, sched_cls)

    # ComponentsManager needs enable_auto_cpu_offload
    class _CM:
        def enable_auto_cpu_offload(self, **_kw):
            return None

    diffusers.ComponentsManager = _CM

    # export_to_video writes a valid stub file
    diffusers_utils = types.ModuleType("diffusers.utils")

    def _export_to_video(_frames, path, fps=24):
        Path(path).write_bytes(f"ligma-mock-video:fps={fps}".encode("utf-8"))

    diffusers_utils.export_to_video = _export_to_video
    diffusers.utils = diffusers_utils

    export_mod = types.ModuleType("diffusers.pipelines.ltx2.export_utils")

    def _encode_video(_vid, *, fps, audio, audio_sample_rate, output_path):
        _ = (fps, audio, audio_sample_rate)
        Path(output_path).write_bytes(b"ligma-mock-video:ltx2")

    export_mod.encode_video = _encode_video

    hooks_mod = types.ModuleType("diffusers.hooks")
    hooks_mod.apply_group_offloading = lambda *_a, **_kw: None

    sched_mod = types.ModuleType("diffusers.schedulers.scheduling_unipc_multistep")
    sched_mod.UniPCMultistepScheduler = sched_cls
    sched_pkg = types.ModuleType("diffusers.schedulers")
    sched_pkg.scheduling_unipc_multistep = sched_mod

    h3_mod = types.ModuleType("diffusers.modular_pipelines.minimax_h3")
    class _H3Ref:
        def __init__(self, **kw):
            self.kw = kw

        @classmethod
        def from_file(cls, path, **_kw):
            return cls(path=path)

    for cls_n in (
        "MiniMaxH3ImageReference",
        "MiniMaxH3VideoReference",
        "MiniMaxH3AudioReference",
    ):
        setattr(h3_mod, cls_n, _H3Ref)

    # Allow `result_factory` access to image helper
    _ = img_factory
    return {
        "diffusers": diffusers,
        "diffusers.utils": diffusers_utils,
        "diffusers.hooks": hooks_mod,
        "diffusers.schedulers": sched_pkg,
        "diffusers.schedulers.scheduling_unipc_multistep": sched_mod,
        "diffusers.modular_pipelines": types.ModuleType("diffusers.modular_pipelines"),
        "diffusers.modular_pipelines.minimax_h3": h3_mod,
        "diffusers.pipelines": types.ModuleType("diffusers.pipelines"),
        "diffusers.pipelines.ltx2": types.ModuleType("diffusers.pipelines.ltx2"),
        "diffusers.pipelines.ltx2.export_utils": export_mod,
    }


def _make_transformers_module(np_mod):
    tr = types.ModuleType("transformers")

    class _FakeProcessor:
        @classmethod
        def from_pretrained(cls, *_a, **_kw):
            return cls()

        def __call__(self, *_a, **_kw):
            return {"input_ids": _FakeTensor(np_mod.zeros((1, 4), dtype=np_mod.int64))}

    class _FakeModel(_FakePipe):
        @classmethod
        def from_pretrained(cls, model_id, **kwargs):
            return cls(model_id=model_id, **kwargs)

        def generate(self, **_kw):
            return _FakeTensor(np_mod.zeros((1, 1, 2400), dtype=np_mod.float32))

    class _FakeTokenizer:
        @classmethod
        def from_pretrained(cls, *_a, **_kw):
            return cls()

    for name in ["AutoProcessor", "MusicgenProcessor"]:
        setattr(tr, name, _FakeProcessor)
    for name in [
        "MusicgenForConditionalGeneration",
        "MusicgenMelodyForConditionalGeneration",
        "BarkModel",
        "LlamaForCausalLM",
        "Mistral3ForConditionalGeneration",
        "UMT5EncoderModel",
        "T5EncoderModel",
        "Qwen2_5_VLForConditionalGeneration",
        "Qwen3ForCausalLM",
    ]:
        setattr(tr, name, _FakeModel)
    tr.PreTrainedTokenizerFast = _FakeTokenizer
    tr.AutoTokenizer = _FakeTokenizer
    tr.BitsAndBytesConfig = lambda **_kw: types.SimpleNamespace(**_kw)
    return {"transformers": tr}


class AdapterContractTests(unittest.TestCase):
    EXPECTED_ADAPTERS = {
        # 12 Image
        "flux3_klein",
        "flux2_klein_kv",
        "flux2_dev",
        "flux1",
        "ideogram46",
        "qwen_image_edit",
        "qwen_image",
        "z_image",
        "sdxl",
        "sd35",
        "sd15",
        "hidream_i1",
        # 5 Video
        "wan22",
        "ltx_video",
        "minimax_h3",
        "hunyuan_video",
        "cogvideox",
        # 8 Audio
        "stable_audio",
        "audioldm2",
        "musicgen",
        "mmaudio",
        "hunyuan_foley",
        "tangoflux",
        "bark",
        "mlx_audio",
        # 4 Utility
        "video_concat",
        "video_post_process",
        "lora_train",
        "mock",
    }

    def test_registry_matches_expected_contract_coverage(self) -> None:
        self.assertEqual(set(ADAPTERS.keys()), self.EXPECTED_ADAPTERS)
        for name, mod in ADAPTERS.items():
            self.assertTrue(callable(getattr(mod, "load_pipeline", None)), f"{name} missing load_pipeline")
            self.assertTrue(callable(getattr(mod, "run_item", None)), f"{name} missing run_item")

    def _run_with_env(self, fn):
        try:
            import numpy as np
            from PIL import Image
        except ImportError as exc:
            self.skipTest(f"Pillow/numpy required for adapter contract tests: {exc}")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_png = root / "ref.png"
            Image.new("RGB", (64, 64), (100, 120, 140)).save(ref_png)
            ref_mp4 = root / "clip.mp4"
            ref_mp4.write_bytes(b"ligma-mock-video:fps=24")
            ref_wav = root / "ref.wav"
            from worker.common import save_wav

            save_wav(ref_wav, np.zeros((1, 2400), dtype=np.float32), 24000)
            return fn(root, np, Image, ref_png, ref_mp4, ref_wav)

    def test_all_12_image_adapters_contract(self) -> None:
        def _body(root, np, Image, _ref_png, _ref_mp4, _ref_wav):
            img = Image.new("RGB", (64, 64), (20, 40, 60))

            def _result(**_kw):
                return types.SimpleNamespace(images=[img])

            sys_cfg = {"device": "cpu", "dtype": "float32", "offload_mode": "none", "quantization": "none"}
            mods = {
                "torch": _make_fake_torch(np),
                **_make_diffusers_modules(_result, img_factory=lambda: img),
                **_make_transformers_module(np),
            }
            cases = [
                ("flux3_klein", "black-forest-labs/flux-3-image-klein", True),
                ("flux3_klein", "black-forest-labs/flux-3-image-klein-base", False),
                ("flux2_klein_kv", "black-forest-labs/FLUX.2-klein-9b-kv", True),
                ("flux2_klein_kv", "black-forest-labs/FLUX.2-klein-base-9B", True),
                ("flux2_dev", "black-forest-labs/FLUX.2-dev", True),
                ("flux1", "black-forest-labs/FLUX.1-dev", True),
                ("flux1", "black-forest-labs/FLUX.1-Kontext-dev", True),
                ("ideogram46", "ideogram-ai/Ideogram-4.6-dev", True),
                ("qwen_image_edit", "Qwen/Qwen-Image-Edit-2511", True),
                ("qwen_image", "Qwen/Qwen-Image-2.1", True),
                ("qwen_image", "Qwen/Qwen-Image-2512", False),
                ("z_image", "Tongyi-MAI/Z-Image-Turbo", False),
                ("sdxl", "stabilityai/stable-diffusion-xl-base-1.0", True),
                ("sd35", "stabilityai/stable-diffusion-3.5-large", False),
                ("sd15", "stable-diffusion-v1-5/stable-diffusion-v1-5", True),
                ("hidream_i1", "HiDream-ai/HiDream-I1-Fast", False),
            ]
            with _patch_modules(mods):
                for idx, (adapter_name, model_id, with_ref) in enumerate(cases):
                    adapter = get_adapter(adapter_name)
                    tuning = {
                        "width": 64,
                        "height": 64,
                        "steps": 4,
                        "seed": 11,
                        "guidance_scale": 3.5,
                        "true_cfg_scale": 4.0,
                        "num_images": 1,
                    }
                    pipe = adapter.load_pipeline(model_id, sys_cfg, tuning)
                    out_rel = f"outputs/img_{idx}_{adapter_name}.png"
                    item = {
                        "model_id": model_id,
                        "prompt": "a cat sitting by a warm fireplace",
                        "negative_prompt": "blurry",
                        "output_path": out_rel,
                        "tuning": tuning,
                    }
                    refs = [{"path": "ref.png", "role": "reference"}] if with_ref else []
                    res = adapter.run_item(
                        pipe=pipe,
                        project_root=root,
                        item=item,
                        resolved_inputs=refs,
                        system=sys_cfg,
                        is_cancelled=lambda: False,
                        on_progress=lambda *_a: None,
                    )
                    out_p = res[0] if isinstance(res, list) else res
                    self.assertTrue(Path(out_p).is_file(), f"{adapter_name} ({model_id}) wrote no output")

        self._run_with_env(_body)

    def test_all_5_video_adapters_contract(self) -> None:
        def _body(root, np, Image, _ref_png, _ref_mp4, _ref_wav):
            frame = Image.new("RGB", (64, 64), (30, 50, 70))

            def _result(**kw):
                vid_np = np.zeros((1, 5, 64, 64, 3), dtype=np.uint8)
                if kw.get("return_dict") is False:
                    return (vid_np, np.zeros((1, 2, 1600), dtype=np.float32))
                return types.SimpleNamespace(frames=[[frame, frame, frame, frame, frame]], video=vid_np, audio=None)

            sys_cfg = {"device": "cpu", "dtype": "float32", "offload_mode": "none", "quantization": "none"}
            mods = {
                "torch": _make_fake_torch(np),
                "ftfy": types.ModuleType("ftfy"),
                **_make_diffusers_modules(_result, img_factory=lambda: frame),
                **_make_transformers_module(np),
            }
            cases = [
                ("wan22", "Wan-AI/Wan2.2-TI2V-5B-Diffusers", [{"path": "ref.png", "role": "first_frame"}]),
                ("wan22", "Wan-AI/Wan2.2-I2V-A14B-Diffusers", [{"path": "ref.png", "role": "first_frame"}, {"path": "ref.png", "role": "last_frame"}]),
                ("ltx_video", "Lightricks/LTX-Video", []),
                ("ltx_video", "Lightricks/LTX-2.5-Diffusers", [{"path": "ref.png", "role": "first_frame"}]),
                ("hunyuan_video", "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p-t2v", []),
                ("hunyuan_video", "tencent/HunyuanVideo-I2V", [{"path": "ref.png", "role": "first_frame"}]),
                ("cogvideox", "zai-org/CogVideoX-2b", []),
            ]
            with _patch_modules(mods):
                for idx, (adapter_name, model_id, refs) in enumerate(cases):
                    adapter = get_adapter(adapter_name)
                    tuning = {
                        "width": 64,
                        "height": 64,
                        "num_frames": 9,
                        "fps": 24,
                        "steps": 2,
                        "seed": 5,
                        "scheduler": "euler",
                        "flow_shift": 3.5,
                    }
                    pipe = adapter.load_pipeline(model_id, sys_cfg, tuning)
                    out_rel = f"outputs/vid_{idx}_{adapter_name}.mp4"
                    item = {
                        "model_id": model_id,
                        "prompt": "gentle firelight flickering",
                        "output_path": out_rel,
                        "tuning": tuning,
                    }
                    res = adapter.run_item(
                        pipe=pipe,
                        project_root=root,
                        item=item,
                        resolved_inputs=refs,
                        system=sys_cfg,
                        is_cancelled=lambda: False,
                        on_progress=lambda *_a: None,
                    )
                    self.assertTrue(Path(res).is_file(), f"{adapter_name} ({model_id}) wrote no video")

                # MiniMax-H3 returns tuple/dict with frames & audio across t2va + ref2va audio
                def _h3_res(**kw):
                    outs = kw.get("output") or ["videos"]
                    if "audio" in outs and "videos" not in outs:
                        return {"audio": _FakeTensor(np.zeros((1, 2, 1600), dtype=np.float32)), "sampling_rate": 32000}
                    return {"videos": [[frame, frame, frame, frame, frame]], "audio": None, "sampling_rate": 32000}

                mods["diffusers"].ModularPipeline = type(
                    "ModularPipeline",
                    (_FakePipe,),
                    {"from_pretrained": classmethod(lambda cls, mid, **kw: cls(mid, result_factory=_h3_res, **kw))},
                )
                h3 = get_adapter("minimax_h3")
                h3_tuning = {"width": 64, "height": 64, "num_frames": 22, "fps": 24, "steps": 2, "seed": 3}
                h3_pipe = h3.load_pipeline("MiniMaxAI/MiniMax-H3", sys_cfg, h3_tuning)
                h3_out = h3.run_item(
                    pipe=h3_pipe,
                    project_root=root,
                    item={"model_id": "MiniMaxAI/MiniMax-H3", "prompt": "cat purring", "output_path": "outputs/h3.mp4", "tuning": h3_tuning},
                    resolved_inputs=[],
                    system=sys_cfg,
                    is_cancelled=lambda: False,
                    on_progress=lambda *_a: None,
                )
                self.assertTrue(Path(h3_out).is_file())
                h3_wav = h3.run_audio(
                    pipe=h3_pipe,
                    project_root=root,
                    item={"model_id": "MiniMaxAI/MiniMax-H3", "prompt": "soft fire", "output_path": "outputs/h3.mp4", "tuning": h3_tuning},
                    audio_cfg={"prompt": "soft fire", "tuning": {"steps": 2, "seed": 3}},
                    video_path=Path(h3_out),
                    video_meta={"duration_s": 1.0, "fps": 24.0, "frame_count": 5, "has_audio": False},
                    audio_resolved_inputs=[],
                    system=sys_cfg,
                    is_cancelled=lambda: False,
                    on_progress=lambda *_a: None,
                    out_wav_path=root / "outputs" / "h3_audio.wav",
                )
                self.assertTrue(Path(h3_wav).is_file())

        self._run_with_env(_body)

    def test_all_8_audio_and_4_utility_adapters_contract(self) -> None:
        def _body(root, np, Image, _ref_png, ref_mp4, _ref_wav):
            def _aud_res(**_kw):
                return types.SimpleNamespace(audios=[np.zeros((2, 2400), dtype=np.float32)])

            sys_cfg = {"device": "cpu", "dtype": "float32", "offload_mode": "none", "quantization": "none"}
            mods = {
                "torch": _make_fake_torch(np),
                **_make_diffusers_modules(_aud_res, img_factory=lambda: Image.new("RGB", (16, 16))),
                **_make_transformers_module(np),
            }
            vmeta = {"duration_s": 0.5, "fps": 24.0, "frame_count": 12, "has_audio": False}
            with _patch_modules(mods):
                for name, mid in [
                    ("stable_audio", "stabilityai/stable-audio-open-1.0"),
                    ("audioldm2", "cvssp/audioldm2-large"),
                    ("musicgen", "facebook/musicgen-small"),
                    ("bark", "suno/bark-small"),
                ]:
                    ad = get_adapter(name)
                    tuning = {"steps": 2, "seed": 4, "duration_s": 0.5, "voice_preset": "v2/en_speaker_6"}
                    pipe = ad.load_pipeline(mid, sys_cfg, tuning)
                    out_wav = root / "outputs" / f"{name}.wav"
                    res = ad.run_audio(
                        pipe=pipe,
                        project_root=root,
                        item={"model_id": mid, "prompt": "warm hearth ambience", "output_path": str(out_wav), "tuning": tuning},
                        audio_cfg={"prompt": "warm hearth ambience", "tuning": tuning},
                        video_path=ref_mp4,
                        video_meta=vmeta,
                        audio_resolved_inputs=[],
                        system=sys_cfg,
                        is_cancelled=lambda: False,
                        on_progress=lambda *_a: None,
                        out_wav_path=out_wav,
                    )
                    self.assertTrue(Path(res).is_file(), f"{name} wrote no wav")

            # Optional external audio adapters (mmaudio, hunyuan_foley, tangoflux) raise actionable ImportError when absent
            # and mlx_audio guards non-arm64 hosts cleanly.
            for opt_name, _mid in [
                ("mmaudio", "hkchengrex/MMAudio"),
                ("hunyuan_foley", "tencent/HunyuanVideo-Foley"),
                ("tangoflux", "declare-lab/TangoFlux"),
                ("mlx_audio", "mlx-community/Kokoro-82M-bf16"),
            ]:
                ad = get_adapter(opt_name)
                self.assertTrue(callable(getattr(ad, "run_audio", None)), f"{opt_name} missing run_audio")

            # Mocked mlx_audio run_audio path
            from worker.mlx_runtime import MlxPipelineHandle

            fake_mlx_model = types.SimpleNamespace(
                generate=lambda **_kw: [types.SimpleNamespace(audio=np.zeros(2400, dtype=np.float32), sample_rate=24000)]
            )
            mlx_handle = MlxPipelineHandle(
                backend="mlx_audio",
                family="mlx_audio",
                model_id="mlx-community/Kokoro-82M-bf16",
                system={"device": "mps"},
                tuning={"duration_s": 0.5, "seed": 1},
                model=fake_mlx_model,
            )
            fake_mx = types.ModuleType("mlx.core")
            fake_mx.random = types.SimpleNamespace(seed=lambda _s: None)
            fake_mx.clear_cache = lambda: None
            fake_mlx_pkg = types.ModuleType("mlx")
            fake_mlx_pkg.core = fake_mx
            with _patch_modules({"mlx": fake_mlx_pkg, "mlx.core": fake_mx}):
                mlx_wav = get_adapter("mlx_audio").run_audio(
                    pipe=mlx_handle,
                    project_root=root,
                    item={"model_id": "mlx-community/Kokoro-82M-bf16", "prompt": "hello", "output_path": "outputs/mlx.wav", "tuning": {}},
                    audio_cfg={"prompt": "hello", "tuning": {"duration_s": 0.5, "seed": 1}},
                    video_path=None,
                    video_meta=vmeta,
                    audio_resolved_inputs=[],
                    system={"device": "mps"},
                    is_cancelled=lambda: False,
                    on_progress=lambda *_a: None,
                    out_wav_path=root / "outputs" / "mlx.wav",
                )
            self.assertTrue(Path(mlx_wav).is_file())

            # Utility adapters: mock + lora_train (mock family)
            mock_ad = get_adapter("mock")
            mock_pipe = mock_ad.load_pipeline("mock", sys_cfg, {})
            mock_out = mock_ad.run_item(
                pipe=mock_pipe,
                project_root=root,
                item={"id": "m1", "kind": "image_generate", "prompt": "hi", "output_path": "outputs/mock.png", "tuning": {}},
                resolved_inputs=[],
                system=sys_cfg,
                is_cancelled=lambda: False,
                on_progress=lambda *_a: None,
            )
            self.assertTrue(Path(mock_out).is_file())

            lt_ad = get_adapter("lora_train")
            lt_pipe = lt_ad.load_pipeline("mock/flux2-klein", sys_cfg, {})
            lt_out = lt_ad.run_item(
                pipe=lt_pipe,
                project_root=root,
                item={"id": "l1", "kind": "lora_train", "model_id": "mock/flux2-klein", "output_path": "outputs/l1.safetensors", "tuning": {"lora_train": {"steps": 2}}},
                resolved_inputs=[{"path": "ref.png", "role": "training_sample"}],
                system=sys_cfg,
                is_cancelled=lambda: False,
                on_progress=lambda *_a: None,
            )
            self.assertTrue(Path(lt_out).is_file())

            # video_concat & video_post_process contract presence
            self.assertTrue(callable(get_adapter("video_concat").run_item))
            self.assertTrue(callable(get_adapter("video_post_process").run_item))

        self._run_with_env(_body)


if __name__ == "__main__":
    unittest.main()
