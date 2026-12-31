"""Unit & IPC integration tests for the ligma Python worker (no GPU required)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
WORKER_MAIN = REPO_ROOT / "worker" / "main.py"


class WorkerProtocolTests(unittest.TestCase):
    def _run_session(self, commands: list[dict]) -> list[dict]:
        payload = "\n".join(json.dumps(c) for c in commands) + "\n"
        proc = subprocess.run(
            [sys.executable, "-u", str(WORKER_MAIN)],
            input=payload,
            capture_output=True,
            text=True,
            check=True,
            timeout=15,
        )
        return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]

    def test_chained_mock_work_items_and_skip_existing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            system = {
                "reuse_pipeline_across_items": True,
                "skip_existing_outputs": True,
            }
            item_a = {
                "id": "headshot-1",
                "adapter": "mock",
                "model_id": "mock/image-v1",
                "output_path": "outputs/headshot.png",
                "tuning": {"steps": 2, "width": 32, "height": 32, "seed": 7},
            }
            item_b = {
                "id": "composite-1",
                "adapter": "mock",
                "model_id": "mock/image-v1",
                "output_path": "outputs/composite.png",
                "tuning": {"steps": 2, "width": 32, "height": 32, "seed": 8},
            }

            events = self._run_session(
                [
                    {
                        "id": 1,
                        "op": "run_item",
                        "project_root": str(root),
                        "system": system,
                        "item": item_a,
                        "resolved_inputs": [],
                    },
                    {
                        "id": 2,
                        "op": "run_item",
                        "project_root": str(root),
                        "system": system,
                        "item": item_b,
                        "resolved_inputs": [
                            {
                                "path": "outputs/headshot.png",
                                "role": "reference",
                                "from_work_item": "headshot-1",
                            }
                        ],
                    },
                    {
                        "id": 3,
                        "op": "run_item",
                        "project_root": str(root),
                        "system": system,
                        "item": item_b,
                        "resolved_inputs": [],
                    },
                    {"id": 4, "op": "shutdown"},
                ]
            )

            # Pipeline loaded only once across items 1 and 2 (same model_id)
            load_events = [e for e in events if e.get("event") == "status" and "Loading" in e.get("message", "")]
            self.assertEqual(len(load_events), 1)

            done_by_id = {e["id"]: e for e in events if e.get("event") == "done"}
            self.assertFalse(done_by_id[1]["skipped"])
            self.assertFalse(done_by_id[2]["skipped"])
            self.assertTrue(done_by_id[3]["skipped"])

            headshot = root / "outputs" / "headshot.png"
            composite = root / "outputs" / "composite.png"
            self.assertTrue(headshot.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))
            self.assertTrue(composite.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))

    def test_missing_chained_input_returns_error_event(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            events = self._run_session(
                [
                    {
                        "id": 1,
                        "op": "run_item",
                        "project_root": tmp,
                        "system": {"skip_existing_outputs": False},
                        "item": {
                            "id": "broken",
                            "adapter": "mock",
                            "model_id": "mock/v1",
                            "output_path": "outputs/out.png",
                            "tuning": {"steps": 1},
                        },
                        "resolved_inputs": [
                            {"path": "assets/missing.png", "role": "reference", "from_work_item": None}
                        ],
                    },
                    {"id": 2, "op": "shutdown"},
                ]
            )
            errors = [e for e in events if e.get("event") == "error"]
            self.assertEqual(len(errors), 1)
            self.assertIn("missing", errors[0]["message"])

    def test_all_registered_adapters_expose_load_and_run_callables(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.adapters import ADAPTERS, get_adapter

        expected = {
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
            "wan22",
            "minimax_h3",
            "ltx_video",
            "hunyuan_video",
            "cogvideox",
            "stable_audio",
            "audioldm2",
            "musicgen",
            "mmaudio",
            "hunyuan_foley",
            "tangoflux",
            "bark",
            "mlx_audio",
            "video_concat",
            "video_post_process",
            "lora_train",
            "mock",
        }
        self.assertEqual(set(ADAPTERS.keys()), expected)
        for name in expected:
            mod = get_adapter(name)
            self.assertTrue(callable(getattr(mod, "load_pipeline", None)), name)
            self.assertTrue(callable(getattr(mod, "run_item", None)), name)
        for multi_audio in ("minimax_h3", "ltx_video"):
            mod = get_adapter(multi_audio)
            self.assertTrue(callable(getattr(mod, "run_audio", None)), multi_audio)

        from worker.adapters.minimax_h3 import snap_minimax_frames

        self.assertEqual(snap_minimax_frames(80), 124)
        self.assertEqual(snap_minimax_frames(124), 124)
        self.assertEqual(snap_minimax_frames(175), 175)
        self.assertEqual(snap_minimax_frames(500), 362)

    def test_video_item_with_mock_audio_runs_post_video_and_cleans_temps(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_wav = root / "assets" / "melody.wav"
            ref_wav.parent.mkdir(parents=True, exist_ok=True)
            ref_wav.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")

            item = {
                "id": "vid-audio-1",
                "kind": "video_generate",
                "adapter": "mock",
                "model_id": "mock/video-v1",
                "output_path": "outputs/clip.mp4",
                "tuning": {"steps": 2, "num_frames": 49, "fps": 24, "seed": 5},
                "audio": {
                    "enabled": True,
                    "adapter": "mock",
                    "model_id": "mock/audio-v1",
                    "prompt": "crackling fireplace",
                    "tuning": {"steps": 2, "seed": 9},
                },
            }
            events = self._run_session(
                [
                    {
                        "id": 1,
                        "op": "run_item",
                        "project_root": str(root),
                        "system": {"skip_existing_outputs": False},
                        "item": item,
                        "resolved_inputs": [],
                        "audio_resolved_inputs": [
                            {
                                "path": "assets/melody.wav",
                                "role": "audio_reference",
                                "from_work_item": None,
                            }
                        ],
                    },
                    {"id": 2, "op": "unload"},
                    {"id": 3, "op": "shutdown"},
                ]
            )
            done = [e for e in events if e.get("event") == "done"]
            self.assertEqual(len(done), 1)
            out_file = root / "outputs" / "clip.mp4"
            self.assertTrue(out_file.is_file())
            content = out_file.read_text(encoding="utf-8")
            self.assertIn("ligma-mock-video:vid-audio-1", content)
            self.assertIn("ligma-mock-audio:mock", content)
            # Temp video_only and audio_only files should be cleaned up.
            self.assertFalse((root / "outputs" / ".clip.video_only.mp4").exists())
            self.assertFalse((root / "outputs" / ".clip.audio_only.wav").exists())

    def test_mux_command_builder_supports_replace_and_mix_modes(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import build_mux_command

        cmd_replace = build_mux_command(
            "ffmpeg", Path("v.mp4"), Path("a.wav"), Path("out.mp4"), "replace", 0.0, False
        )
        self.assertIn("-c:v", cmd_replace)
        self.assertIn("copy", cmd_replace)
        self.assertIn("1:a:0", cmd_replace)

        cmd_mix = build_mux_command(
            "ffmpeg", Path("v.mp4"), Path("a.wav"), Path("out.mp4"), "mix", -3.0, True
        )
        self.assertIn("-filter_complex", cmd_mix)
        joined = " ".join(cmd_mix)
        self.assertIn("amix=inputs=2", joined)
        self.assertIn("normalize=0", joined)
        self.assertIn("volume=-3.00dB", joined)
        self.assertIn("apad", " ".join(cmd_replace))

    def test_opt_float_and_opt_int_preserve_zero_and_handle_none(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import opt_float, opt_int

        d = {"zero_f": 0.0, "zero_i": 0, "none_v": None, "val_f": "4.5", "val_i": "12"}
        self.assertEqual(opt_float(d, "zero_f", 3.5), 0.0)
        self.assertEqual(opt_float(d, "none_v", 3.5), 3.5)
        self.assertEqual(opt_float(d, "missing", 3.5), 3.5)
        self.assertEqual(opt_float(d, "val_f", 3.5), 4.5)
        self.assertEqual(opt_int(d, "zero_i", 28), 0)
        self.assertEqual(opt_int(d, "none_v", 28), 28)
        self.assertEqual(opt_int(d, "missing", 28), 28)
        self.assertEqual(opt_int(d, "val_i", 28), 12)

    def test_resolve_prompt_text_honors_expanded_before_file_and_guards_json(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import resolve_prompt_text

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pfile = root / "prompts" / "shot.txt"
            pfile.parent.mkdir(parents=True, exist_ok=True)
            pfile.write_text("file prompt text", encoding="utf-8")

            # Expanded prompt takes precedence over prompt_file when _using_expanded_prompt=True.
            item_exp = {
                "adapter": "flux2_klein_kv",
                "prompt": "expanded prompt text",
                "prompt_file": "prompts/shot.txt",
                "_using_expanded_prompt": True,
                "input_descriptions": ["should not prepend"],
            }
            self.assertEqual(resolve_prompt_text(root, item_exp), "expanded prompt text")

            # Raw Ideogram JSON prompt must NOT get prose Reference 1: prepended!
            raw_json = '{"high_level_description":"neon diner"}'
            item_ideo = {
                "adapter": "ideogram46",
                "prompt_format": "ideogram_json",
                "prompt": raw_json,
                "input_descriptions": ["A reference portrait"],
            }
            self.assertEqual(resolve_prompt_text(root, item_ideo), raw_json)

            # CLIP-77 SDXL must NOT get raw Reference 1: prose prepended.
            item_sdxl = {
                "adapter": "sdxl",
                "prompt": "studio portrait",
                "input_descriptions": ["A reference portrait"],
            }
            self.assertEqual(resolve_prompt_text(root, item_sdxl), "studio portrait")

    def test_trim_audio_leading_frame_preserves_stereo_alignment(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import trim_audio_leading_frame

        class FakeArray:
            def __init__(self, data: list, ndim: int) -> None:
                self._data = data
                self.ndim = ndim
                self.shape = (len(data),) if ndim == 1 else (len(data), len(data[0]))

            def __getitem__(self, key):
                if self.ndim == 1:
                    return FakeArray(self._data[key], 1)
                r, c = key
                rows = self._data[r]
                return FakeArray([row[c] for row in rows], 2)

        mono = FakeArray(list(range(1000)), 1)
        trimmed = trim_audio_leading_frame(mono, sample_rate=240, fps=24.0)
        self.assertEqual(trimmed.shape, (990,))
        self.assertEqual(trimmed._data[0], 10)

        stereo_cf = FakeArray([list(range(1000)), list(range(1000, 2000))], 2)
        trimmed_st = trim_audio_leading_frame(stereo_cf, sample_rate=240, fps=24.0)
        self.assertEqual(trimmed_st.shape, (2, 990))
        self.assertEqual(trimmed_st._data[1][0], 1010)

    def test_save_generated_images_writes_all_batch_variations(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import save_generated_images

        class DummyImage:
            def __init__(self, tag: bytes) -> None:
                self.tag = tag

            def convert(self, _mode: str) -> "DummyImage":
                return self

            def save(self, path: Path) -> None:
                Path(path).write_bytes(self.tag)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "outputs" / "shot.png"
            out.parent.mkdir(parents=True, exist_ok=True)
            paths = save_generated_images(
                [DummyImage(b"IMG1"), DummyImage(b"IMG2"), DummyImage(b"IMG3")], out, {}
            )
            self.assertEqual([p.name for p in paths], ["shot.png", "shot_b2.png", "shot_b3.png"])
            self.assertEqual(paths[0].read_bytes(), b"IMG1")
            self.assertEqual(paths[1].read_bytes(), b"IMG2")
            self.assertEqual(paths[2].read_bytes(), b"IMG3")

    def test_pipeline_manager_releases_old_pipeline_weakref_on_unload(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import gc
        import weakref
        from worker.main import PipelineManager

        class FakePipe:
            pass

        mgr = PipelineManager()
        p = FakePipe()
        ref = weakref.ref(p)
        mgr._key = ("mock", "m1", "{}")
        mgr._pipe = p
        del p
        self.assertIsNotNone(ref())
        mgr.unload()
        gc.collect()
        self.assertIsNone(ref())

    def test_stdout_isolation_prevents_third_party_print_from_corrupting_jsonl(self) -> None:
        # Verify worker/main.py redirects stray print() to stderr while JSONL stays valid on stdout.
        code = (
            "import sys; sys.path.insert(0, %r); "
            "from worker.common import init_protocol_stdout, emit_event; "
            "init_protocol_stdout(); "
            "print('STRAY THIRD PARTY NOISE'); "
            "emit_event({'event': 'ready', 'ok': True})"
        ) % str(REPO_ROOT)
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        lines = [line for line in proc.stdout.splitlines() if line.strip()]
        self.assertEqual(len(lines), 1)
        self.assertEqual(json.loads(lines[0]), {"event": "ready", "ok": True})
        self.assertIn("STRAY THIRD PARTY NOISE", proc.stderr)

    def test_standalone_audio_generate_item_writes_valid_wav(self) -> None:
        import wave

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            item = {
                "id": "aud-1",
                "kind": "audio_generate",
                "adapter": "mock",
                "model_id": "mock/audio-v1",
                "prompt": "warm acoustic guitar beside a fireplace",
                "output_path": "outputs/audio-1.wav",
                "tuning": {"steps": 2, "seed": 11, "duration_s": 1.0},
            }
            events = self._run_session(
                [
                    {
                        "id": 1,
                        "op": "run_item",
                        "project_root": str(root),
                        "system": {"skip_existing_outputs": False},
                        "item": item,
                        "resolved_inputs": [],
                    },
                    {"id": 2, "op": "unload"},
                    {"id": 3, "op": "shutdown"},
                ]
            )
            done = [e for e in events if e.get("event") == "done"]
            self.assertEqual(len(done), 1)
            wav_path = root / "outputs" / "audio-1.wav"
            self.assertTrue(wav_path.is_file())
            with wave.open(str(wav_path), "rb") as wf:
                self.assertEqual(wf.getframerate(), 16000)
                self.assertEqual(wf.getnframes(), 16000)

    def test_audioldm2_compat_patch_and_legacy_callback(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import types
        from worker.adapters.audioldm2 import _patch_language_model_compat

        class FakeLM:
            pass

        pipe = types.SimpleNamespace(language_model=FakeLM())
        self.assertFalse(hasattr(pipe.language_model, "_update_model_kwargs_for_generation"))
        _patch_language_model_compat(pipe)
        self.assertTrue(callable(pipe.language_model._update_model_kwargs_for_generation))

        # Verify cache key fallback works without torch tensors when attention_mask is omitted.
        fake_outputs = {"cache": "dummy_dynamic_cache"}
        updated = pipe.language_model._update_model_kwargs_for_generation(fake_outputs, {})
        self.assertEqual(updated.get("past_key_values"), "dummy_dynamic_cache")

    def test_hunyuan_foley_config_resolution_prefers_snapshot_and_falls_back(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import os
        from worker.adapters.hunyuan_foley import _resolve_config_path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snap_dir = root / "snap"
            snap_dir.mkdir()
            prev_hf = os.environ.get("HF_HOME")
            try:
                os.environ["HF_HOME"] = str(root / "hf_home")
                fallback = Path(_resolve_config_path(str(snap_dir)))
                self.assertTrue(fallback.is_file())
                self.assertIn("HunyuanVideo-Foley-XXL", fallback.read_text(encoding="utf-8"))

                # When the checkpoint directory ships a YAML, prefer it over fallback.
                snap_yaml = snap_dir / "hunyuanvideo-foley-xxl.yaml"
                snap_yaml.write_text("model_config: {}\n", encoding="utf-8")
                self.assertEqual(_resolve_config_path(str(snap_dir)), str(snap_yaml))
            finally:
                if prev_hf is None:
                    os.environ.pop("HF_HOME", None)
                else:
                    os.environ["HF_HOME"] = prev_hf

    def test_hunyuan_foley_compat_shim_restores_removed_symbols(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import types
        from unittest.mock import patch
        from worker.adapters.hunyuan_foley import _ensure_hunyuan_foley_compat

        fake_torch = types.SimpleNamespace(jit=types.SimpleNamespace())
        fake_tpu = types.SimpleNamespace()
        fake_transformers = types.SimpleNamespace(pytorch_utils=fake_tpu)
        with patch.dict(
            sys.modules,
            {
                "torch": fake_torch,
                "transformers": fake_transformers,
                "transformers.pytorch_utils": fake_tpu,
            },
        ):
            _ensure_hunyuan_foley_compat()
            self.assertTrue(callable(getattr(fake_torch.jit, "script", None)))
            fn = lambda x: x  # noqa: E731
            self.assertIs(fake_torch.jit.script(fn), fn)
            self.assertTrue(callable(getattr(fake_tpu, "find_pruneable_heads_and_indices", None)))
            self.assertTrue(callable(getattr(fake_tpu, "prune_linear_layer", None)))

    def test_atomic_temp_path_and_video_export_cleanup(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import types
        from unittest.mock import patch
        from worker.common import atomic_temp_path, export_to_video_atomic

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "outputs" / "clip.mp4"
            tmp_p = atomic_temp_path(out, "vidtmp")
            self.assertTrue(tmp_p.name.startswith(".clip.vidtmp."))
            self.assertEqual(tmp_p.suffix, ".mp4")
            self.assertEqual(tmp_p.parent, out.parent)

            seen_paths: list[Path] = []

            def fake_export(frames, output_video_path, fps=16):
                p = Path(output_video_path)
                seen_paths.append(p)
                # Final path must not exist yet during write!
                self.assertNotEqual(p, out)
                p.write_bytes(b"FAKE-MP4-COMPLETE")

            fake_utils = types.SimpleNamespace(export_to_video=fake_export)
            fake_diffusers = types.SimpleNamespace(utils=fake_utils)
            with patch.dict(
                sys.modules,
                {"diffusers": fake_diffusers, "diffusers.utils": fake_utils},
            ):
                res = export_to_video_atomic([], out, fps=24)
            self.assertEqual(res, out)
            self.assertEqual(out.read_bytes(), b"FAKE-MP4-COMPLETE")
            self.assertFalse(seen_paths[0].exists())

            # Failure cleans up temp file and leaves prior good output untouched.
            def failing_export(frames, output_video_path, fps=16):
                Path(output_video_path).write_bytes(b"PARTIAL")
                raise RuntimeError("encoder boom")

            fake_utils_fail = types.SimpleNamespace(export_to_video=failing_export)
            fake_diffusers_fail = types.SimpleNamespace(utils=fake_utils_fail)
            with patch.dict(
                sys.modules,
                {"diffusers": fake_diffusers_fail, "diffusers.utils": fake_utils_fail},
            ):
                with self.assertRaises(RuntimeError):
                    export_to_video_atomic([], out, fps=24)
            self.assertEqual(out.read_bytes(), b"FAKE-MP4-COMPLETE")
            leftovers = [p for p in out.parent.iterdir() if p.name.startswith(".clip.vidtmp.")]
            self.assertEqual(leftovers, [])

    def test_multi_lora_resolution_scales_fusing_and_wan_dual_transformer(self) -> None:
        import os
        from unittest.mock import patch

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import maybe_load_lora, normalize_lora_configs, resolve_lora_source
        from worker.main import PipelineManager

        # 1. Normalization handles structured `loras` and falls back to legacy `lora_weights`.
        self.assertEqual(
            normalize_lora_configs({"lora_weights": "org/legacy-lora"}),
            [{"repo_id": "org/legacy-lora", "weight_name": None, "scale": 1.0, "target": None}],
        )
        self.assertEqual(
            normalize_lora_configs(
                {
                    "lora_weights": "ignored/legacy",
                    "loras": [
                        {"repo_id": "org/lora-a", "weight_name": "a.safetensors", "scale": 0.75},
                        {"repo_id": "org/lora-b", "scale": 0.4},
                    ],
                }
            ),
            [
                {"repo_id": "org/lora-a", "weight_name": "a.safetensors", "scale": 0.75, "target": None},
                {"repo_id": "org/lora-b", "weight_name": None, "scale": 0.4, "target": None},
            ],
        )

        # 2. Local HF cache auto-detects non-default `.safetensors` filenames.
        with tempfile.TemporaryDirectory() as tmp:
            hf_home = Path(tmp)
            snap = (
                hf_home
                / "hub"
                / "models--studio--flux2-klein-watercolor"
                / "snapshots"
                / "rev1"
            )
            snap.mkdir(parents=True)
            (snap / "watercolor_v1.safetensors").write_bytes(b"ST")
            with patch.dict(os.environ, {"HF_HOME": str(hf_home)}):
                src, wn = resolve_lora_source("studio/flux2-klein-watercolor", None)
            self.assertEqual(Path(src), snap)
            self.assertEqual(wn, "watercolor_v1.safetensors")

        # 3. Multi-LoRA loading calls `load_lora_weights` + `set_adapters` with scales & Wan target.
        class FakeDualPipe:
            def __init__(self) -> None:
                self.transformer_2 = object()
                self.loads: list[tuple[str, dict]] = []
                self.set_calls: list[tuple[list[str], list[float]]] = []
                self.fused: list[dict] = []

            def load_lora_weights(self, source: str, **kwargs: object) -> None:
                self.loads.append((source, kwargs))

            def set_adapters(self, names: list[str], adapter_weights: list[float]) -> None:
                self.set_calls.append((list(names), list(adapter_weights)))

            def fuse_lora(self, **kwargs: object) -> None:
                self.fused.append(kwargs)

        pipe = FakeDualPipe()
        maybe_load_lora(
            pipe,
            {
                "loras": [
                    {"repo_id": "studio/high-lora", "weight_name": "high.safetensors", "scale": 0.8},
                    {
                        "repo_id": "studio/low-lora",
                        "weight_name": "wan_low_noise.safetensors",
                        "scale": 0.6,
                    },
                ]
            },
            {"quantization": "none"},
        )
        self.assertEqual(len(pipe.loads), 2)
        self.assertEqual(pipe.loads[0][1]["adapter_name"], "ligma_lora_0")
        self.assertNotIn("load_into_transformer_2", pipe.loads[0][1])
        self.assertEqual(pipe.loads[1][1]["adapter_name"], "ligma_lora_1")
        self.assertTrue(pipe.loads[1][1].get("load_into_transformer_2"))
        self.assertEqual(pipe.set_calls, [(["ligma_lora_0", "ligma_lora_1"], [0.8, 0.6])])
        self.assertEqual(pipe.fused, [])

        # 4. Single LoRA with `fuse_if_unquantized=True` fuses on BF16, skips fuse on BnB NF4!
        class FakeSinglePipe(FakeDualPipe):
            def __init__(self) -> None:
                super().__init__()
                del self.transformer_2

        p_bf16 = FakeSinglePipe()
        maybe_load_lora(
            p_bf16,
            {"loras": [{"repo_id": "ideogram-ai/TurboTime", "scale": 0.9}]},
            {"quantization": "none"},
            fuse_if_unquantized=True,
        )
        self.assertEqual(len(p_bf16.fused), 1)
        self.assertEqual(p_bf16.fused[0]["lora_scale"], 0.9)

        p_nf4 = FakeSinglePipe()
        maybe_load_lora(
            p_nf4,
            {"loras": [{"repo_id": "ideogram-ai/TurboTime", "scale": 0.9}]},
            {"quantization": "bnb_nf4"},
            fuse_if_unquantized=True,
        )
        self.assertEqual(p_nf4.fused, [])
        self.assertEqual(p_nf4.set_calls, [(["ligma_lora_0"], [0.9])])

        # 5. PipelineManager signature invalidates whenever LoRA repo/file/scale changes.
        sig_a = PipelineManager._system_signature(
            {"device": "cuda"},
            {"loras": [{"repo_id": "a/b", "scale": 0.8}]},
        )
        sig_b = PipelineManager._system_signature(
            {"device": "cuda"},
            {"loras": [{"repo_id": "a/b", "scale": 0.5}]},
        )
        self.assertNotEqual(sig_a, sig_b)

        # 6. `resolve_prompt_text` automatically prepends unquoted active LoRA triggers without
        #    duplicating user-placed triggers or breaking Ideogram JSON.
        from worker.common import resolve_prompt_text

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            item_plain = {
                "adapter": "flux2_klein_kv",
                "model_id": "black-forest-labs/FLUX.2-klein-9b-kv",
                "prompt": "a tabby cat by the fireplace",
                "tuning": {
                    "loras": [
                        {
                            "repo_id": "studio/watercolor",
                            "trigger_word": "wtrclr style",
                            "auto_apply_trigger": True,
                        },
                        {
                            "repo_id": "studio/manual-off",
                            "trigger_word": "ignored_tok",
                            "auto_apply_trigger": False,
                        },
                    ]
                },
            }
            self.assertEqual(
                resolve_prompt_text(root, item_plain),
                "wtrclr style, a tabby cat by the fireplace",
            )
            # Already present mid-sentence -> no duplicate prepend!
            item_present = dict(item_plain, prompt="a Wtrclr Style painting of a cat")
            self.assertEqual(
                resolve_prompt_text(root, item_present),
                "a Wtrclr Style painting of a cat",
            )
            # Ideogram JSON injects inside high_level_description, keeping valid JSON.
            item_ideo = {
                "adapter": "ideogram46",
                "prompt_format": "ideogram_json",
                "prompt": json.dumps({"high_level_description": "A neon diner."}),
                "tuning": item_plain["tuning"],
            }
            out_ideo = json.loads(resolve_prompt_text(root, item_ideo))
            self.assertEqual(out_ideo["high_level_description"], "wtrclr style, A neon diner.")

    def test_mixed_lora_and_fused_qkv_lokr_stacking_bakes_unfused_first(self) -> None:
        import struct

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import maybe_load_lora

        def write_st(path: Path, header_dict: dict) -> None:
            raw = json.dumps(header_dict).encode("utf-8")
            path.write_bytes(struct.pack("<Q", len(raw)) + raw)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            lora_file = root / "standard_lora.safetensors"
            lokr_file = root / "bfl_lokr.safetensors"
            write_st(
                lora_file,
                {"transformer_blocks.0.attn.to_q.lora_A.weight": {"dtype": "BF16", "shape": [8, 8], "data_offsets": [0, 0]}},
            )
            write_st(
                lokr_file,
                {"transformer_blocks.0.attn.to_qkv.lokr_w1": {"dtype": "BF16", "shape": [8, 8], "data_offsets": [0, 0]}},
            )

            class FakeFlux2Pipe:
                def __init__(self) -> None:
                    self.active_unfused = False
                    self.fused_qkv = False
                    self.events: list[tuple] = []

                def load_lora_weights(self, source: str, **kwargs: object) -> None:
                    wn = str(kwargs.get("weight_name") or "")
                    if "lokr" in wn:
                        if self.active_unfused:
                            raise ValueError(
                                "This LoKr checkpoint targets fused QKV projections, but an adapter is already loaded on the unfused projections"
                            )
                        self.fused_qkv = True
                    else:
                        self.active_unfused = True
                    self.events.append(("load", wn, kwargs.get("adapter_name")))

                def set_adapters(self, names: list[str], adapter_weights: list[float]) -> None:
                    self.events.append(("set_adapters", list(names), list(adapter_weights)))

                def fuse_lora(self, **kwargs: object) -> None:
                    self.events.append(("fuse_lora", kwargs.get("lora_scale"), kwargs.get("adapter_names")))

                def unload_lora_weights(self) -> None:
                    self.active_unfused = False
                    self.events.append(("unload",))

            # Even when user lists LoKr FIRST and LoRA SECOND, worker reorders unfused LoRA first,
            # bakes it at its exact scale, unloads PEFT wrappers, loads LoKr cleanly on top, and
            # ALSO bakes + unloads the LoKr before `apply_offload` so `sequential_cpu` / `group_leaf`
            # never leave `nn.ParameterDict` weights on `meta` / CPU!
            pipe = FakeFlux2Pipe()
            maybe_load_lora(
                pipe,
                {
                    "loras": [
                        {"repo_id": str(lokr_file), "scale": 0.65},
                        {"repo_id": str(lora_file), "scale": 0.85},
                    ]
                },
                {"quantization": "none"},
            )
            self.assertTrue(pipe.fused_qkv)
            self.assertEqual(
                pipe.events,
                [
                    ("load", "standard_lora.safetensors", "ligma_lora_0"),
                    ("set_adapters", ["ligma_lora_0"], [0.85]),
                    ("fuse_lora", 1.0, ["ligma_lora_0"]),
                    ("unload",),
                    ("load", "bfl_lokr.safetensors", "ligma_lora_1"),
                    ("set_adapters", ["ligma_lora_1"], [0.65]),
                    ("fuse_lora", 1.0, ["ligma_lora_1"]),
                    ("unload",),
                ],
            )

            # Reactive fallback also handles uncached Hub LoKr repos where header wasn't on disk yet.
            pipe2 = FakeFlux2Pipe()
            maybe_load_lora(
                pipe2,
                {
                    "loras": [
                        {"repo_id": "remote/std-lora", "weight_name": "std.safetensors", "scale": 0.7},
                        {"repo_id": "remote/flux2-lokr", "weight_name": "bfl_lokr.safetensors", "scale": 0.9},
                    ]
                },
                {"quantization": "none"},
            )
            self.assertTrue(pipe2.fused_qkv)
            self.assertEqual(
                pipe2.events,
                [
                    ("load", "std.safetensors", "ligma_lora_0"),
                    ("set_adapters", ["ligma_lora_0"], [0.7]),
                    ("fuse_lora", 1.0, ["ligma_lora_0"]),
                    ("unload",),
                    ("load", "bfl_lokr.safetensors", "ligma_lora_1"),
                    ("set_adapters", ["ligma_lora_1"], [0.9]),
                    ("fuse_lora", 1.0, ["ligma_lora_1"]),
                    ("unload",),
                ],
            )

            # Single standalone LoKr checkpoint is ALSO baked + unloaded for offload safety.
            pipe3 = FakeFlux2Pipe()
            maybe_load_lora(
                pipe3,
                {"loras": [{"repo_id": str(lokr_file), "scale": 0.8}]},
                {"quantization": "none"},
            )
            self.assertEqual(
                pipe3.events,
                [
                    ("load", "bfl_lokr.safetensors", "ligma_lora_0"),
                    ("set_adapters", ["ligma_lora_0"], [0.8]),
                    ("fuse_lora", 1.0, ["ligma_lora_0"]),
                    ("unload",),
                ],
            )

            # Post-load ParameterDict detection catches uncached remote LoKr loaded alone!
            class FakeLoKrMod:
                base_layer = object()
                lokr_w1 = {"ligma_lora_0": object()}

                def children(self):
                    return []

            class FakeTransformer:
                def modules(self):
                    return [FakeLoKrMod()]

            pipe4 = FakeFlux2Pipe()
            pipe4.transformer = FakeTransformer()
            maybe_load_lora(
                pipe4,
                {"loras": [{"repo_id": "remote/uncached-lokr", "weight_name": "weights.safetensors", "scale": 0.75}]},
                {"quantization": "none"},
            )
            self.assertEqual(
                pipe4.events,
                [
                    ("load", "weights.safetensors", "ligma_lora_0"),
                    ("set_adapters", ["ligma_lora_0"], [0.75]),
                    ("fuse_lora", 1.0, ["ligma_lora_0"]),
                    ("unload",),
                ],
            )

    def test_cuda_helpers_and_audio_prompt_file_and_step_callback(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import (
            CancelledError,
            cuda_device_index,
            is_cuda_device,
            make_step_callback,
            maybe_load_lora,
            resolve_audio_prompt_text,
        )

        self.assertTrue(is_cuda_device("cuda"))
        self.assertTrue(is_cuda_device("cuda:1"))
        self.assertFalse(is_cuda_device("mps"))
        self.assertFalse(is_cuda_device("cpu"))
        self.assertEqual(cuda_device_index("cuda"), 0)
        self.assertEqual(cuda_device_index("cuda:2"), 2)

        with tempfile.TemporaryDirectory() as td:
            pf = Path(td) / "prompt.txt"
            pf.write_text("rain on a tin roof", encoding="utf-8")
            got = resolve_audio_prompt_text({}, {"prompt": "", "prompt_file": str(pf)})
            self.assertEqual(got, "rain on a tin roof")

        events = []
        cb = make_step_callback("Test", 4, lambda: False, lambda s, t, m: events.append((s, t, m)))
        cb(None, 0, None, {"latents": None})
        self.assertEqual(events, [(1, 4, "Test step 1/4")])

        cancel_cb = make_step_callback("Test", 4, lambda: True, lambda *_: None)
        with self.assertRaises(CancelledError):
            cancel_cb(None, 0, None, {})

        # Single-transformer pipeline defining `transformer_2 = None` must NOT pass load_into_transformer_2.
        class SingleWanPipe:
            transformer_2 = None

            def __init__(self):
                self.kwargs = {}

            def load_lora_weights(self, _src, **kwargs):
                self.kwargs = kwargs

            def set_adapters(self, *_args, **_kwargs):
                pass

        with tempfile.TemporaryDirectory() as td:
            lora_file = Path(td) / "low_noise_style.safetensors"
            lora_file.write_bytes(b"\x08\x00\x00\x00\x00\x00\x00\x00{}")
            p = SingleWanPipe()
            maybe_load_lora(p, {"loras": [{"repo_id": str(lora_file), "scale": 1.0}]}, {})
            self.assertNotIn("load_into_transformer_2", p.kwargs)

    def test_wan22_gguf_resolution_pairs_dual_experts_and_handles_single_5b(self) -> None:
        import os

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.adapters.wan22 import (
            _default_wan_base_repo,
            resolve_wan_gguf_sources,
        )

        # Base repo mapping for Diffusers config/VAE/UMT5
        self.assertEqual(
            _default_wan_base_repo("QuantStack/Wan2.2-I2V-A14B-GGUF"),
            "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        )
        self.assertEqual(
            _default_wan_base_repo("QuantStack/Wan2.2-T2V-A14B-GGUF"),
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        )
        self.assertEqual(
            _default_wan_base_repo("QuantStack/Wan2.2-TI2V-5B-GGUF"),
            "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        )
        self.assertEqual(
            _default_wan_base_repo("city96/Wan2.1-I2V-14B-480P-gguf"),
            "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
        )

        # Non-GGUF Diffusers repo passes straight through
        self.assertEqual(
            resolve_wan_gguf_sources("Wan-AI/Wan2.2-I2V-A14B-Diffusers", None),
            (None, None, "Wan-AI/Wan2.2-I2V-A14B-Diffusers"),
        )

        prev_hf_home = os.environ.get("HF_HOME")
        try:
            with tempfile.TemporaryDirectory() as td:
                os.environ["HF_HOME"] = td
                # 1. Dual-expert subfolder layout (QuantStack/Wan2.2-I2V-A14B-GGUF)
                snap = (
                    Path(td)
                    / "hub"
                    / "models--QuantStack--Wan2.2-I2V-A14B-GGUF"
                    / "snapshots"
                    / "abc123"
                )
                (snap / "HighNoise").mkdir(parents=True, exist_ok=True)
                (snap / "LowNoise").mkdir(parents=True, exist_ok=True)
                hi_q4 = snap / "HighNoise" / "Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf"
                lo_q4 = snap / "LowNoise" / "Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf"
                hi_q6 = snap / "HighNoise" / "Wan2.2-I2V-A14B-HighNoise-Q6_K.gguf"
                lo_q6 = snap / "LowNoise" / "Wan2.2-I2V-A14B-LowNoise-Q6_K.gguf"
                umt5 = snap / "umt5-xxl-encoder-Q5_K_M.gguf"
                for f in (hi_q4, lo_q4, hi_q6, lo_q6, umt5):
                    f.write_bytes(b"GGUF")

                # Auto-select prefers paired Q4_K_M and ignores umt5
                h, l, base = resolve_wan_gguf_sources("QuantStack/Wan2.2-I2V-A14B-GGUF", None)
                self.assertEqual(Path(h), hi_q4)
                self.assertEqual(Path(l), lo_q4)
                self.assertEqual(base, "Wan-AI/Wan2.2-I2V-A14B-Diffusers")

                # Selecting HighNoise Q6_K pairs automatically with LowNoise Q6_K
                h2, l2, _ = resolve_wan_gguf_sources(
                    "QuantStack/Wan2.2-I2V-A14B-GGUF",
                    "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q6_K.gguf",
                )
                self.assertEqual(Path(h2), hi_q6)
                self.assertEqual(Path(l2), lo_q6)

                # Selecting LowNoise Q6_K pairs automatically with HighNoise Q6_K
                h3, l3, _ = resolve_wan_gguf_sources(
                    "QuantStack/Wan2.2-I2V-A14B-GGUF",
                    "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q6_K.gguf",
                )
                self.assertEqual(Path(h3), hi_q6)
                self.assertEqual(Path(l3), lo_q6)

                # 2. Missing partner expert raises actionable RuntimeError
                snap_missing = (
                    Path(td)
                    / "hub"
                    / "models--bullerwins--Wan2.2-I2V-A14B-GGUF"
                    / "snapshots"
                    / "def456"
                )
                snap_missing.mkdir(parents=True, exist_ok=True)
                (snap_missing / "wan2.2_i2v_high_noise_14B_Q4_K_M.gguf").write_bytes(b"GGUF")
                with self.assertRaises(RuntimeError) as ctx:
                    resolve_wan_gguf_sources("bullerwins/Wan2.2-I2V-A14B-GGUF", None)
                self.assertIn("Low-Noise", str(ctx.exception))

                # 3. Single-transformer 5B GGUF returns (path, None, TI2V-5B base)
                snap_5b = (
                    Path(td)
                    / "hub"
                    / "models--QuantStack--Wan2.2-TI2V-5B-GGUF"
                    / "snapshots"
                    / "ghi789"
                )
                snap_5b.mkdir(parents=True, exist_ok=True)
                f5b = snap_5b / "Wan2.2-TI2V-5B-Q4_K_M.gguf"
                f5b.write_bytes(b"GGUF")
                h5, l5, b5 = resolve_wan_gguf_sources("QuantStack/Wan2.2-TI2V-5B-GGUF", None)
                self.assertEqual(Path(h5), f5b)
                self.assertIsNone(l5)
                self.assertEqual(b5, "Wan-AI/Wan2.2-TI2V-5B-Diffusers")
        finally:
            if prev_hf_home is None:
                os.environ.pop("HF_HOME", None)
            else:
                os.environ["HF_HOME"] = prev_hf_home

    def test_apply_offload_sets_low_cpu_mem_usage_and_release_hooks_cleans_up(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import apply_offload, release_pipeline_hooks

        class FakeTorch:
            @staticmethod
            def device(name: str) -> str:
                return f"dev:{name}"

        class FakeRegistry:
            def __init__(self) -> None:
                self.removed: list[str] = []

            def remove_hook(self, name: str, recurse: bool = False) -> None:
                self.removed.append(name)

        class FakeMod:
            def __init__(self) -> None:
                self._diffusers_hook = FakeRegistry()

            def modules(self):
                return [self]

        class FakePipe:
            def __init__(self) -> None:
                self.group_kwargs: dict = {}
                self.removed_all = False
                self.unloaded = False
                self.mod = FakeMod()
                self.components = {"transformer": self.mod}

            def enable_group_offload(self, **kwargs) -> None:
                self.group_kwargs = kwargs

            def remove_all_hooks(self) -> None:
                self.removed_all = True

            def unload(self) -> None:
                self.unloaded = True

        pipe = FakePipe()
        apply_offload(
            pipe,
            FakeTorch,
            {
                "offload_mode": "group_leaf",
                "group_offload_non_blocking": True,
                "group_offload_use_stream": False,
            },
            "cuda",
        )
        self.assertEqual(pipe.group_kwargs.get("offload_type"), "leaf_level")
        self.assertTrue(pipe.group_kwargs.get("low_cpu_mem_usage"))

        release_pipeline_hooks(pipe)
        self.assertTrue(pipe.unloaded)
        self.assertTrue(pipe.removed_all)
        self.assertIn("group_offloading", pipe.mod._diffusers_hook.removed)

    def test_worker_reuses_single_execution_thread_across_items(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import threading
        from worker import main as worker_main

        seen_threads: list[int] = []
        cleanup_calls = 0

        class FakeAdapter:
            def load_pipeline(self, model_id, system, tuning):
                return {"model_id": model_id}

            def run_item(self, pipe, project_root, item, resolved_inputs, system, is_cancelled, on_progress):
                seen_threads.append(threading.get_ident())
                out = project_root / item["output_path"]
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"ok")
                return out

        orig_get = worker_main.get_adapter
        orig_cleanup = worker_main.cleanup_gpu
        orig_emit = worker_main.emit_event
        events: list[dict] = []

        def fake_cleanup():
            nonlocal cleanup_calls
            cleanup_calls += 1

        try:
            worker_main.get_adapter = lambda _name: FakeAdapter()
            worker_main.cleanup_gpu = fake_cleanup
            worker_main.emit_event = lambda ev: events.append(ev)

            with tempfile.TemporaryDirectory() as td:
                cmds = [
                    json.dumps(
                        {
                            "id": i,
                            "op": "run_item",
                            "project_root": td,
                            "system": {"reuse_pipeline_across_items": True},
                            "item": {
                                "adapter": "mock",
                                "model_id": "mock/wan",
                                "kind": "video_generate",
                                "output_path": f"outputs/v{i}.mp4",
                                "tuning": {},
                            },
                            "resolved_inputs": [],
                            "audio_resolved_inputs": [],
                        }
                    )
                    for i in (1, 2)
                ] + [json.dumps({"id": 0, "op": "shutdown"})]

                orig_stdin = sys.stdin
                orig_init = worker_main.init_protocol_stdout
                orig_wd = worker_main._install_parent_death_watchdog
                try:
                    import io

                    sys.stdin = io.StringIO("\n".join(cmds) + "\n")
                    worker_main.init_protocol_stdout = lambda: None
                    worker_main._install_parent_death_watchdog = lambda: None
                    rc = worker_main.main()
                    self.assertEqual(rc, 0)
                finally:
                    sys.stdin = orig_stdin
                    worker_main.init_protocol_stdout = orig_init
                    worker_main._install_parent_death_watchdog = orig_wd
        finally:
            worker_main.get_adapter = orig_get
            worker_main.cleanup_gpu = orig_cleanup
            worker_main.emit_event = orig_emit

        self.assertEqual(len(seen_threads), 2)
        self.assertEqual(seen_threads[0], seen_threads[1])
        # cleanup_gpu runs after item 1, after item 2, and during shutdown unload.
        self.assertGreaterEqual(cleanup_calls, 3)

    def test_switch_pipeline_class_preserves_dtypes_and_offload_hooks_without_calling_to(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import switch_pipeline_class

        class FakeComp:
            def __init__(self, dtype: str) -> None:
                self.dtype = dtype

        class BasePipe:
            _optional_components = ["image_encoder"]

            def __init__(self, text_encoder, transformer, vae, boundary_ratio=None):
                self.components = {
                    "text_encoder": text_encoder,
                    "transformer": transformer,
                    "vae": vae,
                }
                self.config = {
                    "_name_or_path": "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
                    "boundary_ratio": boundary_ratio,
                }
                self._all_hooks = ["model_cpu_hook"]
                self._offload_device = "cuda:0"
                self._offload_gpu_id = 0

        class TargetI2VPipe:
            _optional_components = ["image_encoder"]

            def __init__(
                self,
                text_encoder,
                transformer,
                vae,
                image_encoder=None,
                boundary_ratio=None,
                expand_timesteps=False,
            ):
                self.text_encoder = text_encoder
                self.transformer = transformer
                self.vae = vae
                self.image_encoder = image_encoder
                self.config = {
                    "boundary_ratio": boundary_ratio,
                    "expand_timesteps": expand_timesteps,
                }
                self.components = {
                    "text_encoder": text_encoder,
                    "transformer": transformer,
                    "vae": vae,
                    "image_encoder": image_encoder,
                }
                self.to_called = False

            @classmethod
            def _get_signature_keys(cls, _obj):
                return (
                    ["text_encoder", "transformer", "vae", "image_encoder"],
                    ["boundary_ratio", "expand_timesteps"],
                )

            def register_to_config(self, **kwargs):
                self.config.update(kwargs)

            def to(self, *_args, **_kwargs):
                self.to_called = True
                raise AssertionError("switch_pipeline_class must never call .to(dtype=float32)")

        base = BasePipe(
            text_encoder=FakeComp("bfloat16"),
            transformer=FakeComp("uint8-gguf"),
            vae=FakeComp("float32"),
            boundary_ratio=0.9,
        )
        wrapped = switch_pipeline_class(TargetI2VPipe, base)
        self.assertIsInstance(wrapped, TargetI2VPipe)
        self.assertFalse(wrapped.to_called)
        self.assertEqual(wrapped.text_encoder.dtype, "bfloat16")
        self.assertEqual(wrapped.transformer.dtype, "uint8-gguf")
        self.assertEqual(wrapped.vae.dtype, "float32")
        self.assertEqual(wrapped.config.get("boundary_ratio"), 0.9)
        self.assertEqual(wrapped.config.get("_name_or_path"), "Wan-AI/Wan2.2-T2V-A14B-Diffusers")
        self.assertEqual(wrapped._all_hooks, ["model_cpu_hook"])
        self.assertEqual(wrapped._offload_device, "cuda:0")
        self.assertEqual(wrapped._offload_gpu_id, 0)

        # Ensure zero raw `.from_pipe(` calls remain in any adapter.
        adapters_dir = REPO_ROOT / "worker" / "adapters"
        for py_file in sorted(adapters_dir.glob("*.py")):
            self.assertNotIn(
                ".from_pipe(",
                py_file.read_text(encoding="utf-8"),
                f"{py_file.name} should use switch_pipeline_class instead of raw .from_pipe()",
            )

    def test_worker_startup_requires_only_stdlib_without_numpy_or_torch(self) -> None:
        """Guards against eager third-party imports in `worker/adapters/*` breaking bare CI Python."""
        code = (
            "import sys\n"
            "class _Block:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in {'numpy', 'torch', 'diffusers', 'PIL', 'cv2', 'spandrel'}:\n"
            "            raise ModuleNotFoundError(f'blocked optional dep: {name}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, _Block())\n"
            "import worker.main\n"
            "import worker.adapters\n"
            "import worker.postprocess\n"
            "assert worker.adapters.get_adapter('mock') is not None\n"
            "assert worker.adapters.get_adapter('video_post_process') is not None\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}")

    def test_apple_silicon_mps_fallback_env_and_bnb_nf4_guards(self) -> None:
        import os

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import configure_cuda_env, resolve_bnb_nf4

        prev = os.environ.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)
        try:
            configure_cuda_env({"device": "mps"})
            self.assertEqual(os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"), "1")
            # Respect explicit user override
            os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
            configure_cuda_env({"device": "mps"})
            self.assertEqual(os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK"), "0")
        finally:
            if prev is None:
                os.environ.pop("PYTORCH_ENABLE_MPS_FALLBACK", None)
            else:
                os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = prev

        # CUDA allows bnb_nf4; MPS gracefully skips bnb_nf4 on standard checkpoints.
        self.assertTrue(resolve_bnb_nf4({"quantization": "bnb_nf4"}, "cuda", "black-forest-labs/FLUX.2-dev"))
        self.assertFalse(resolve_bnb_nf4({"quantization": "bnb_nf4"}, "mps", "black-forest-labs/FLUX.2-dev"))
        self.assertFalse(resolve_bnb_nf4({"quantization": "none"}, "cuda", "black-forest-labs/FLUX.2-dev"))

        # Pre-quantized BnB repos fail fast with a clear error on MPS.
        with self.assertRaises(RuntimeError) as ctx:
            resolve_bnb_nf4(
                {"quantization": "none"},
                "mps",
                "diffusers/FLUX.2-dev-bnb-4bit",
                pre_4bit=True,
            )
        self.assertIn("bitsandbytes", str(ctx.exception))

    def test_mlx_runtime_routing_memory_clamping_and_mps_staged_offload(self) -> None:
        import types

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.adapters import get_adapter
        from worker.common import enable_mps_staged_offload, release_pipeline_hooks
        from worker.mlx_runtime import (
            MlxPipelineHandle,
            configure_mlx_memory,
            is_mlx_low_ram,
            is_mlx_repo_id,
            resolve_mlx_quant_bits,
            should_use_mlx,
        )

        # 1. Adapter registry exposes `mlx_audio`
        mlx_audio_mod = get_adapter("mlx_audio")
        self.assertTrue(callable(getattr(mlx_audio_mod, "load_pipeline", None)))
        self.assertTrue(callable(getattr(mlx_audio_mod, "run_item", None)))
        self.assertTrue(callable(getattr(mlx_audio_mod, "run_audio", None)))

        # 2. MLX repo detection & pre-quant bit-width resolution
        self.assertTrue(is_mlx_repo_id("mflux-community/FLUX.2-klein-9B-mlx-8bit"))
        self.assertTrue(is_mlx_repo_id("mlx-community/LTX-2-dev-bf16"))
        self.assertTrue(is_mlx_repo_id("argmaxinc/mlx-FLUX.1-schnell"))
        self.assertFalse(is_mlx_repo_id("black-forest-labs/FLUX.2-klein-9b-kv"))
        self.assertIsNone(
            resolve_mlx_quant_bits("mflux-community/FLUX.2-klein-9B-mlx-8bit", {"quantization": "mlx_4bit"})
        )
        self.assertEqual(
            resolve_mlx_quant_bits("black-forest-labs/FLUX.2-klein-9b-kv", {"quantization": "mlx_4bit"}),
            4,
        )
        self.assertEqual(
            resolve_mlx_quant_bits("black-forest-labs/FLUX.2-klein-9b-kv", {"quantization": "mlx_8bit"}),
            8,
        )
        self.assertTrue(is_mlx_low_ram({"offload_mode": "staged_unload"}))
        self.assertFalse(is_mlx_low_ram({"offload_mode": "none"}))

        if sys.platform == "darwin":
            self.assertTrue(should_use_mlx("mflux-community/FLUX.1-schnell-mlx-4bit", {"device": "auto"}))
            self.assertTrue(should_use_mlx("black-forest-labs/FLUX.1-schnell", {"device": "mlx"}))
            self.assertTrue(
                should_use_mlx("black-forest-labs/FLUX.1-schnell", {"device": "auto", "quantization": "mlx_4bit"})
            )
            self.assertFalse(should_use_mlx("black-forest-labs/FLUX.1-schnell", {"device": "mps"}))

        # 3. `configure_mlx_memory` clamps wired limit safely to Metal max_recommended_working_set_size
        # Avoid calling `import mlx.core` directly here: in headless/sandboxed macOS sessions where
        # Metal init fails, a second import of native `mlx.core` aborts inside nanobind.
        recorded: dict[str, int] = {}
        real_mx = sys.modules.get("mlx.core")
        if real_mx is not None:
            fake_metal = types.SimpleNamespace(
                device_info=lambda: {"max_recommended_working_set_size": 16 * 1024**3}
            )
            with (
                mock.patch.object(real_mx, "metal", fake_metal),
                mock.patch.object(real_mx, "set_cache_limit", lambda b: recorded.__setitem__("cache", b)),
                mock.patch.object(real_mx, "set_wired_limit", lambda b: recorded.__setitem__("wired", b)),
                mock.patch.object(real_mx, "clear_cache", lambda: recorded.__setitem__("cleared", 1)),
            ):
                applied = configure_mlx_memory({"mlx_cache_limit_gb": 4.0, "mlx_wired_limit_gb": 64.0})
                self.assertEqual(applied["cache_limit_bytes"], 4 * 1024**3)
                self.assertEqual(applied["wired_limit_bytes"], 16 * 1024**3)
                self.assertEqual(recorded["wired"], 16 * 1024**3)
        else:
            fake_mx = types.ModuleType("mlx.core")
            fake_metal = types.SimpleNamespace(
                device_info=lambda: {"max_recommended_working_set_size": 16 * 1024**3}
            )
            fake_mx.metal = fake_metal
            fake_mx.set_cache_limit = lambda b: recorded.__setitem__("cache", b)
            fake_mx.set_wired_limit = lambda b: recorded.__setitem__("wired", b)
            fake_mx.clear_cache = lambda: recorded.__setitem__("cleared", 1)
            fake_pkg = types.ModuleType("mlx")
            fake_pkg.core = fake_mx
            import contextlib

            @contextlib.contextmanager
            def _patch_only(overrides: dict[str, object]):
                missing = object()
                saved = {k: sys.modules.get(k, missing) for k in overrides}
                sys.modules.update(overrides)
                try:
                    yield
                finally:
                    for k, prev in saved.items():
                        if prev is missing:
                            sys.modules.pop(k, None)
                        else:
                            sys.modules[k] = prev  # type: ignore[assignment]

            with _patch_only({"mlx": fake_pkg, "mlx.core": fake_mx}):
                applied = configure_mlx_memory({"mlx_cache_limit_gb": 4.0, "mlx_wired_limit_gb": 64.0})
                self.assertEqual(applied["cache_limit_bytes"], 4 * 1024**3)
                self.assertEqual(applied["wired_limit_bytes"], 16 * 1024**3)
                self.assertEqual(recorded["wired"], 16 * 1024**3)

        # 4. `enable_mps_staged_offload` swaps components one-at-a-time and empties MPS cache
        events: list[str] = []

        class FakeHandle:
            def __init__(self, hooks_list: list, fn: Any) -> None:
                self._hooks = hooks_list
                self._fn = fn
                self.removed = False

            def remove(self) -> None:
                self.removed = True
                if self._fn in self._hooks:
                    self._hooks.remove(self._fn)

        class FakeComp:
            def __init__(self, name: str) -> None:
                self.name = name
                self.device = "mps"
                self._hooks: list = []

            def to(self, dev: str) -> Any:
                self.device = dev
                events.append(f"{self.name}->{dev}")
                return self

            def register_forward_pre_hook(self, fn: Any) -> FakeHandle:
                self._hooks.append(fn)
                return FakeHandle(self._hooks, fn)

            def __call__(self) -> None:
                for fn in list(self._hooks):
                    fn(self, ())

        class FakeMpsPipe:
            def __init__(self) -> None:
                self.text_encoder = FakeComp("te")
                self.transformer = FakeComp("dit")
                self.vae = FakeComp("vae")

        fake_torch = types.SimpleNamespace(
            mps=types.SimpleNamespace(empty_cache=lambda: events.append("mps.empty_cache"))
        )
        pipe = FakeMpsPipe()
        staged = enable_mps_staged_offload(pipe, fake_torch)
        self.assertEqual(staged, ["text_encoder", "transformer", "vae"])
        self.assertEqual(pipe.text_encoder.device, "cpu")
        self.assertEqual(pipe.transformer.device, "cpu")
        pipe.text_encoder()
        self.assertEqual(pipe.text_encoder.device, "mps")
        pipe.transformer()
        self.assertEqual(pipe.text_encoder.device, "cpu")
        self.assertEqual(pipe.transformer.device, "mps")
        self.assertIn("mps.empty_cache", events)
        pipe.vae()
        self.assertEqual(pipe.transformer.device, "cpu")
        self.assertEqual(pipe.vae.device, "mps")
        release_pipeline_hooks(pipe)
        self.assertEqual(pipe._ligma_mps_stage_handles, [])

        # 5. `mlx_audio.run_audio` synthesizes WAV cleanly from a fake MLX model
        class FakeAudioResult:
            def __init__(self) -> None:
                self.audio = [0.0, 0.1, -0.1, 0.0] * 100
                self.sample_rate = 24000

        class FakeMlxAudioModel:
            sample_rate = 24000

            def generate(self, text: str, voice: str | None = None, temperature: float = 0.7):
                yield FakeAudioResult()

        with tempfile.TemporaryDirectory() as td:
            out_wav = Path(td) / "kokoro.wav"
            handle = MlxPipelineHandle(
                backend="mlx_audio",
                family="mlx_audio",
                model_id="mlx-community/Kokoro-82M-bf16",
                model=FakeMlxAudioModel(),
                system={},
                tuning={},
            )
            saved = mlx_audio_mod.run_audio(
                pipe=handle,
                project_root=Path(td),
                item={"prompt": "Hello Apple Silicon"},
                audio_cfg={"prompt": "Hello Apple Silicon", "tuning": {"voice_preset": "af_heart"}},
                video_path=None,
                video_meta={"duration_s": 2.0},
                audio_resolved_inputs=[],
                system={},
                is_cancelled=lambda: False,
                on_progress=lambda *_a: None,
                out_wav_path=out_wav,
            )
            self.assertTrue(saved.is_file())
            self.assertGreater(saved.stat().st_size, 44)

    def test_review_fixes_hunyuan_import_nostdin_path_guard_and_audio_prompt_root(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.adapters import hunyuan_video
        from worker.common import build_mux_command, resolve_audio_prompt_text

        # 1. `hunyuan_video` imports `export_to_video_atomic` cleanly.
        self.assertTrue(callable(getattr(hunyuan_video, "export_to_video_atomic", None)))

        # 2. `build_mux_command` passes `-nostdin` so FFmpeg never reads JSONL stdin.
        cmd = build_mux_command("ffmpeg", Path("v.mp4"), Path("a.wav"), Path("o.mp4"))
        self.assertIn("-nostdin", cmd)

        # 3. `resolve_audio_prompt_text` resolves relative `prompt_file` under `project_root`
        # and refuses path traversal outside `project_root`.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "prompts").mkdir()
            (root / "prompts" / "aud.txt").write_text("rain on tin roof", encoding="utf-8")
            got = resolve_audio_prompt_text(
                {"prompt": "fallback"},
                {"prompt": "", "prompt_file": "prompts/aud.txt"},
                project_root=root,
            )
            self.assertEqual(got, "rain on tin roof")
            escaped = resolve_audio_prompt_text(
                {"prompt": "fallback"},
                {"prompt": "", "prompt_file": "../escape.txt"},
                project_root=root,
            )
            self.assertEqual(escaped, "fallback")

        # 4. Worker rejects path traversal in `output_path` cleanly with an error event.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            with subprocess.Popen(
                [sys.executable, "-u", str(WORKER_MAIN)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                cwd=str(REPO_ROOT),
            ) as proc:
                assert proc.stdin is not None and proc.stdout is not None
                proc.stdin.write(
                    json.dumps(
                        {
                            "id": 99,
                            "op": "run_item",
                            "project_root": str(root),
                            "system": {},
                            "item": {
                                "id": "bad",
                                "name": "Bad",
                                "kind": "image_generate",
                                "adapter": "mock",
                                "model_id": "mock/test",
                                "prompt": "hi",
                                "output_path": "../escape.png",
                                "tuning": {},
                            },
                            "resolved_inputs": [],
                        }
                    )
                    + "\n"
                )
                proc.stdin.write(json.dumps({"id": 100, "op": "shutdown"}) + "\n")
                proc.stdin.flush()
                events = [json.loads(line) for line in proc.stdout if line.strip()]
                proc.wait(timeout=10)
            err_events = [e for e in events if e.get("id") == 99 and e.get("event") == "error"]
            self.assertEqual(len(err_events), 1)
            self.assertIn("escapes", err_events[0]["message"])

    def test_flux2_klein_base_encodes_negative_prompt_embeds_instead_of_raw_kwarg(self) -> None:
        """Flux2KleinPipeline accepts `negative_prompt_embeds` (not `negative_prompt`) and repeats
        embeds internally by `num_images_per_prompt`, so pre-encoding must pass `num_images_per_prompt=1`."""
        try:
            import torch  # noqa: F401
            from PIL import Image
        except Exception:
            self.skipTest("requires torch + Pillow")

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.adapters import flux2_klein

        encode_calls: list[dict[str, object]] = []
        pipe_calls: list[dict[str, object]] = []

        class _FakeOut:
            def __init__(self, n: int) -> None:
                self.images = [Image.new("RGB", (16, 16), (12, 34, 56)) for _ in range(n)]

        class _FakeFlux2KleinPipe:
            _execution_device = "cpu"

            def encode_prompt(self, prompt, device=None, num_images_per_prompt=1):
                encode_calls.append(
                    {
                        "prompt": prompt,
                        "device": device,
                        "num_images_per_prompt": num_images_per_prompt,
                    }
                )
                return f"embeds:{prompt}", "ids"

            def __call__(
                self,
                image=None,
                prompt=None,
                height=None,
                width=None,
                num_inference_steps=50,
                guidance_scale=4.0,
                num_images_per_prompt=1,
                generator=None,
                negative_prompt_embeds=None,
                callback_on_step_end=None,
                callback_on_step_end_tensor_inputs=None,
            ):
                pipe_calls.append(
                    {
                        "prompt": prompt,
                        "num_inference_steps": num_inference_steps,
                        "guidance_scale": guidance_scale,
                        "num_images_per_prompt": num_images_per_prompt,
                        "negative_prompt_embeds": negative_prompt_embeds,
                    }
                )
                return _FakeOut(num_images_per_prompt)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            item = {
                "id": "klein-base-1",
                "model_id": "black-forest-labs/FLUX.2-klein-base-9B",
                "prompt": "editorial portrait",
                "negative_prompt": "blurry, deformed hands",
                "output_path": "outputs/base.png",
                "tuning": {
                    "width": 512,
                    "height": 512,
                    "guidance_scale": 4.0,
                    "num_images_per_prompt": 2,
                },
            }
            out = flux2_klein.run_item(
                _FakeFlux2KleinPipe(),
                root,
                item,
                [],
                {},
                lambda: False,
                lambda *_a: None,
            )
            self.assertIsInstance(out, list)
            self.assertEqual(len(encode_calls), 1)
            self.assertEqual(encode_calls[0]["prompt"], "blurry, deformed hands")
            self.assertEqual(encode_calls[0]["num_images_per_prompt"], 1)
            self.assertEqual(len(pipe_calls), 1)
            self.assertEqual(pipe_calls[0]["num_inference_steps"], 40)
            self.assertEqual(pipe_calls[0]["guidance_scale"], 4.0)
            self.assertEqual(pipe_calls[0]["negative_prompt_embeds"], "embeds:blurry, deformed hands")

    def test_flux3_klein_distilled_and_base_modular_pipeline_contracts(self) -> None:
        """FLUX.3 distilled runs 16 steps without negative_prompt or guider; Base updates guider
        guidance_scale, passes negative_prompt, and snaps resolution to 16 px."""
        try:
            import torch  # noqa: F401
            from PIL import Image
        except Exception:
            self.skipTest("requires torch + Pillow")

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.adapters import flux3_klein

        distilled_calls: list[dict[str, object]] = []

        class _FakeDistilledPipe:
            guider = None

            def __call__(self, **kwargs):
                distilled_calls.append(kwargs)
                n = int(kwargs.get("num_images_per_prompt", 1))
                return [Image.new("RGB", (32, 32), (20, 40, 60)) for _ in range(n)]

        base_calls: list[dict[str, object]] = []

        class _FakeGuider:
            def __init__(self, guidance_scale: float = 3.5) -> None:
                self.guidance_scale = guidance_scale

            def new(self, guidance_scale: float = 3.5) -> "_FakeGuider":
                return _FakeGuider(guidance_scale=guidance_scale)

        class _FakeBasePipe:
            def __init__(self) -> None:
                self.guider = _FakeGuider(3.5)

            def __call__(self, **kwargs):
                base_calls.append(kwargs)
                n = int(kwargs.get("num_images_per_prompt", 1))
                return [Image.new("RGB", (32, 32), (80, 90, 100)) for _ in range(n)]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Distilled: 16 steps default, no negative_prompt, output="images"
            dist_item = {
                "id": "f3-dist",
                "model_id": "black-forest-labs/flux-3-image-klein",
                "prompt": "A red fox in snow",
                "negative_prompt": "should be ignored",
                "output_path": "outputs/f3_dist.png",
                "tuning": {"width": 1024, "height": 1024},
            }
            out_dist = flux3_klein.run_item(
                _FakeDistilledPipe(),
                root,
                dist_item,
                [],
                {},
                lambda: False,
                lambda *_a: None,
            )
            self.assertTrue(isinstance(out_dist, Path) and out_dist.is_file())
            self.assertEqual(len(distilled_calls), 1)
            self.assertEqual(distilled_calls[0]["num_inference_steps"], 16)
            self.assertEqual(distilled_calls[0]["output"], "images")
            self.assertNotIn("negative_prompt", distilled_calls[0])

            # Base: 50 steps default, guider updated to 4.2, negative_prompt passed
            base_pipe = _FakeBasePipe()
            base_item = {
                "id": "f3-base",
                "model_id": "black-forest-labs/flux-3-image-klein-base",
                "prompt": "A blue morpho butterfly",
                "negative_prompt": "blurry",
                "output_path": "outputs/f3_base.png",
                "tuning": {"width": 1020, "height": 1020, "guidance_scale": 4.2, "num_images_per_prompt": 2},
            }
            out_base = flux3_klein.run_item(
                base_pipe,
                root,
                base_item,
                [],
                {},
                lambda: False,
                lambda *_a: None,
            )
            self.assertIsInstance(out_base, list)
            self.assertEqual(len(out_base), 2)
            self.assertAlmostEqual(base_pipe.guider.guidance_scale, 4.2, places=3)
            self.assertEqual(base_calls[0]["num_inference_steps"], 50)
            self.assertEqual(base_calls[0]["negative_prompt"], "blurry")
            self.assertEqual(base_calls[0]["width"], 1024)
            self.assertEqual(base_calls[0]["height"], 1024)

    def test_mps_staged_offload_prefers_model_cpu_offload_and_hardens_manual_fallback(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import enable_mps_staged_offload, release_pipeline_hooks

        # 1. Diffusers pipelines with `model_cpu_offload_seq` use native
        #    `enable_model_cpu_offload(device="mps")` so `_execution_device` is `mps:0`.
        offload_calls: list[str] = []

        class _DiffusersLikePipe:
            model_cpu_offload_seq = "text_encoder->transformer->vae"
            text_encoder = object()
            transformer = object()
            vae = object()

            def enable_model_cpu_offload(self, device=None):
                offload_calls.append(str(device))

        staged = enable_mps_staged_offload(_DiffusersLikePipe(), object())
        self.assertEqual(offload_calls, ["mps"])
        self.assertEqual(staged, ["text_encoder", "transformer", "vae"])

        # 2. Custom pipelines without `model_cpu_offload_seq` fall back to manual hooks
        #    that set `_hf_hook.execution_device = mps`, move incoming CPU tensors to mps,
        #    and hook `vae.decoder` for `vae.decode()`.
        class _FakeTensor:
            def __init__(self, device: str = "cpu") -> None:
                self.device = device

            def to(self, dev: str) -> "_FakeTensor":
                return _FakeTensor(str(dev))

        class _FakeTorch:
            Tensor = _FakeTensor

            @staticmethod
            def device(name: str) -> str:
                return name

            class mps:
                clears = 0

                @classmethod
                def empty_cache(cls) -> None:
                    cls.clears += 1

        class _FakeMod:
            def __init__(self) -> None:
                self.device = "cpu"
                self.hooks: list[tuple[object, bool]] = []

            def to(self, dev: str) -> "_FakeMod":
                self.device = str(dev)
                return self

            def register_forward_pre_hook(self, fn, with_kwargs: bool = False):
                self.hooks.append((fn, with_kwargs))

                class _H:
                    def remove(self_h) -> None:
                        pass

                return _H()

        class _FakeVae(_FakeMod):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = _FakeMod()
                self.decoder = _FakeMod()

        class _CustomPipe:
            def __init__(self) -> None:
                self.text_encoder = _FakeMod()
                self.vae = _FakeVae()

        cp = _CustomPipe()
        staged2 = enable_mps_staged_offload(cp, _FakeTorch)
        self.assertEqual(staged2, ["text_encoder", "vae"])
        self.assertEqual(cp.text_encoder._hf_hook.execution_device, "mps")
        # Calling text_encoder pre-hook stages it to mps AND moves CPU tensors to mps.
        te_hook, te_kw = cp.text_encoder.hooks[0]
        self.assertTrue(te_kw)
        new_args, new_kwargs = te_hook(cp.text_encoder, (_FakeTensor("cpu"),), {"mask": _FakeTensor("cpu")})
        self.assertEqual(cp.text_encoder.device, "mps")
        self.assertEqual(new_args[0].device, "mps")
        self.assertEqual(new_kwargs["mask"].device, "mps")
        # Calling vae.decoder pre-hook unloads text_encoder -> cpu, clears mps cache, stages vae -> mps.
        dec_hook, _ = cp.vae.decoder.hooks[0]
        dec_args, _ = dec_hook(cp.vae.decoder, (_FakeTensor("cpu"),), {})
        self.assertEqual(cp.text_encoder.device, "cpu")
        self.assertEqual(cp.vae.device, "mps")
        self.assertEqual(dec_args[0].device, "mps")
        self.assertGreaterEqual(_FakeTorch.mps.clears, 1)
        release_pipeline_hooks(cp)
        self.assertFalse(hasattr(cp.text_encoder, "_hf_hook"))

    def test_mps_staged_offload_minimax_h3_vae_apply_forward_hook_and_transformer_ref(
        self,
    ) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import (
            attach_stage_status_hooks,
            attach_transformer_step_hooks,
            enable_mps_staged_offload,
            release_pipeline_hooks,
        )

        class _FakeTensor:
            def __init__(self, device: str = "cpu") -> None:
                self.device = device

            def to(self, dev: str) -> "_FakeTensor":
                return _FakeTensor(str(dev))

        class _FakeTorch:
            Tensor = _FakeTensor

            @staticmethod
            def device(name: str) -> str:
                return name

            class mps:
                clears = 0

                @classmethod
                def empty_cache(cls) -> None:
                    cls.clears += 1

        class _FakeMod:
            def __init__(self) -> None:
                self.device = "cpu"
                self.pre_hooks: list[tuple[object, bool]] = []
                self.fwd_hooks: list[object] = []

            def to(self, dev: str) -> "_FakeMod":
                self.device = str(dev)
                return self

            def register_forward_pre_hook(self, fn, with_kwargs: bool = False):
                self.pre_hooks.append((fn, with_kwargs))

                class _H:
                    def remove(self_h) -> None:
                        pass

                return _H()

            def register_forward_hook(self, fn):
                self.fwd_hooks.append(fn)

                class _H:
                    def remove(self_h) -> None:
                        pass

                return _H()

        class _FakeMiniMaxVae(_FakeMod):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = _FakeMod()
                self.decoder = _FakeMod()
                self.quant_conv = _FakeMod()
                self.post_quant_conv = _FakeMod()

            def to(self, dev: str) -> "_FakeMiniMaxVae":
                super().to(dev)
                self.encoder.to(dev)
                self.decoder.to(dev)
                self.quant_conv.to(dev)
                self.post_quant_conv.to(dev)
                return self

            def decode(self, z: _FakeTensor) -> str:
                # Simulates Diffusers `@apply_forward_hook` calling `_hf_hook.pre_forward(self)`
                # before `self.post_quant_conv(z)` runs inside `AutoencoderKLMiniMaxH3.decode`.
                if hasattr(self, "_hf_hook") and hasattr(self._hf_hook, "pre_forward"):
                    self._hf_hook.pre_forward(self)
                if self.post_quant_conv.device != z.device:
                    raise RuntimeError(
                        f"weight is on {self.post_quant_conv.device}, input is on {z.device}"
                    )
                return self.post_quant_conv.device

        class _FakeMiniMaxAudioVae(_FakeMod):
            def __init__(self) -> None:
                super().__init__()
                self.encoder = _FakeMod()
                self.decoder = _FakeMod()
                self.dec_in_proj = _FakeMod()
                self.pre_block = _FakeMod()

            def to(self, dev: str) -> "_FakeMiniMaxAudioVae":
                super().to(dev)
                self.encoder.to(dev)
                self.decoder.to(dev)
                self.dec_in_proj.to(dev)
                self.pre_block.to(dev)
                return self

            def decode(self, z: _FakeTensor) -> str:
                if hasattr(self, "_hf_hook") and hasattr(self._hf_hook, "pre_forward"):
                    self._hf_hook.pre_forward(self)
                if self.dec_in_proj.device != z.device:
                    raise RuntimeError(
                        f"weight is on {self.dec_in_proj.device}, input is on {z.device}"
                    )
                return self.dec_in_proj.device

        class _FakeMiniMaxRefPipe:
            def __init__(self) -> None:
                self.text_encoder = _FakeMod()
                self.transformer_ref = _FakeMod()
                self.vae = _FakeMiniMaxVae()
                self.audio_vae = _FakeMiniMaxAudioVae()
                self.custom_extra = _FakeMod()
                self.components = {
                    "text_encoder": self.text_encoder,
                    "transformer_ref": self.transformer_ref,
                    "vae": self.vae,
                    "audio_vae": self.audio_vae,
                    "custom_extra": self.custom_extra,
                }

        pipe = _FakeMiniMaxRefPipe()
        staged = enable_mps_staged_offload(pipe, _FakeTorch)
        self.assertEqual(
            staged,
            ["text_encoder", "transformer_ref", "vae", "audio_vae", "custom_extra"],
        )
        # 1. `transformer_ref` stages onto MPS and is discovered by step/stage hooks.
        tx_hook, _ = pipe.transformer_ref.pre_hooks[0]
        tx_hook(pipe.transformer_ref, (_FakeTensor("cpu"),), {})
        self.assertEqual(pipe.transformer_ref.device, "mps")
        # 2. `vae.decode` via `@apply_forward_hook` offloads `transformer_ref` -> cpu
        #    and moves `vae` + `post_quant_conv` -> mps before `post_quant_conv` executes.
        self.assertEqual(pipe.vae.decode(_FakeTensor("mps")), "mps")
        self.assertEqual(pipe.transformer_ref.device, "cpu")
        self.assertEqual(pipe.vae.post_quant_conv.device, "mps")
        self.assertTrue(pipe.vae.post_quant_conv.pre_hooks)
        # 3. `audio_vae.decode` offloads `vae` -> cpu and stages `audio_vae` + `dec_in_proj` -> mps.
        self.assertEqual(pipe.audio_vae.decode(_FakeTensor("mps")), "mps")
        self.assertEqual(pipe.vae.device, "cpu")
        self.assertEqual(pipe.audio_vae.dec_in_proj.device, "mps")
        self.assertTrue(pipe.audio_vae.dec_in_proj.pre_hooks)
        # 4. Step & stage status hooks bind to `transformer_ref` when `transformer` is absent.
        step_handles = attach_transformer_step_hooks(
            pipe, 10, "MiniMax-H3 (ref2va)", lambda *_: None, lambda: False, _FakeTorch
        )
        self.assertEqual(len(step_handles), 2)
        stage_events: list[tuple[str, str]] = []
        stage_handles = attach_stage_status_hooks(pipe, lambda k, m: stage_events.append((k, m)))
        self.assertTrue(stage_handles)
        pipe.transformer_ref.pre_hooks[-1][0](pipe.transformer_ref, ())
        self.assertTrue(any("denoising" in msg.lower() for _, msg in stage_events))
        release_pipeline_hooks(pipe)
        self.assertFalse(hasattr(pipe.vae, "_hf_hook"))
        self.assertFalse(hasattr(pipe.audio_vae, "_hf_hook"))
        self.assertFalse(hasattr(pipe.transformer_ref, "_hf_hook"))

        # 5. Custom `enable_model_cpu_offload(device=...)` overrides without `model_cpu_offload_seq`
        #    (e.g. `AudioLDM2Pipeline`) take the native MPS path, while legacy CUDA-only overrides
        #    (`MusicLDMPipeline(gpu_id=0)`) fall back to manual staging and hook CLAP's `text_model`.
        native_calls: list[str] = []

        class _AudioLDM2LikePipe:
            model_cpu_offload_seq = None
            text_encoder = _FakeMod()
            unet = _FakeMod()
            vae = _FakeMod()

            def enable_model_cpu_offload(self, gpu_id=None, device="cuda"):
                native_calls.append(str(device))

        staged_aldm = enable_mps_staged_offload(_AudioLDM2LikePipe(), _FakeTorch)
        self.assertEqual(native_calls, ["mps"])
        self.assertEqual(staged_aldm, ["text_encoder", "unet", "vae"])

        class _FakeClap(_FakeMod):
            def __init__(self) -> None:
                super().__init__()
                self.text_model = _FakeMod()
                self.text_projection = _FakeMod()

            def to(self, dev: str) -> "_FakeClap":
                super().to(dev)
                self.text_model.to(dev)
                self.text_projection.to(dev)
                return self

        class _MusicLDMLikePipe:
            model_cpu_offload_seq = None

            def __init__(self) -> None:
                self.text_encoder = _FakeClap()
                self.unet = _FakeMod()

            def enable_model_cpu_offload(self, gpu_id=0):
                raise AssertionError("legacy CUDA-only override must not be called on MPS")

        mldm = _MusicLDMLikePipe()
        staged_mldm = enable_mps_staged_offload(mldm, _FakeTorch)
        self.assertEqual(staged_mldm, ["text_encoder", "unet"])
        self.assertTrue(mldm.text_encoder.text_model.pre_hooks)
        tm_hook, _ = mldm.text_encoder.text_model.pre_hooks[0]
        moved_args, _ = tm_hook(mldm.text_encoder.text_model, (_FakeTensor("cpu"),), {})
        self.assertEqual(mldm.text_encoder.device, "mps")
        self.assertEqual(mldm.text_encoder.text_projection.device, "mps")
        self.assertEqual(moved_args[0].device, "mps")
        release_pipeline_hooks(mldm)

    def test_hunyuan15_and_stable_audio_callback_signature_guards(self) -> None:
        try:
            import numpy as np
            import torch  # noqa: F401
        except Exception:
            self.skipTest("requires numpy + torch")

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.adapters import hunyuan_video, stable_audio

        # 1. StableAudioPipeline uses legacy `callback` + `callback_steps` (NOT `callback_on_step_end`).
        sa_calls: list[dict[str, object]] = []

        class _FakeAudioOut:
            audios = [np.zeros((2, 441), dtype=np.float32)]

        class _FakeStableAudioPipe:
            class vae:
                sampling_rate = 44100

            def __call__(
                self,
                prompt=None,
                audio_end_in_s=None,
                num_inference_steps=100,
                guidance_scale=7.0,
                negative_prompt=None,
                num_waveforms_per_prompt=1,
                generator=None,
                callback=None,
                callback_steps=1,
            ):
                sa_calls.append({"callback": callback, "callback_steps": callback_steps})
                if callable(callback):
                    callback(0, 0, None)
                return _FakeAudioOut()

        with tempfile.TemporaryDirectory() as td:
            wav_out = Path(td) / "sa.wav"
            progress_events: list[tuple[int, int, str]] = []
            res = stable_audio.run_audio(
                _FakeStableAudioPipe(),
                Path(td),
                {"prompt": "rain"},
                {"model_id": "stabilityai/stable-audio-open-1.0", "prompt": "rain", "tuning": {"steps": 10}},
                None,
                {"duration_s": 2.0},
                [],
                {},
                lambda: False,
                lambda s, t, m: progress_events.append((s, t, m)),
                wav_out,
            )
            self.assertTrue(res.is_file())
            self.assertEqual(len(sa_calls), 1)
            self.assertTrue(callable(sa_calls[0]["callback"]))
            self.assertEqual(sa_calls[0]["callback_steps"], 1)
            self.assertEqual(len(progress_events), 1)

        # 2. HunyuanVideo15Pipeline omits `callback_on_step_end` completely.
        hv_calls: list[dict[str, object]] = []

        class _FakeHvOut:
            frames = [[np.zeros((16, 16, 3), dtype=np.uint8) for _ in range(5)]]

        class _FakeHunyuan15Pipe:
            def __call__(
                self,
                prompt=None,
                negative_prompt=None,
                height=None,
                width=None,
                num_frames=61,
                num_inference_steps=30,
                generator=None,
            ):
                hv_calls.append({"prompt": prompt, "negative_prompt": negative_prompt, "width": width})
                return _FakeHvOut()

        orig_export = hunyuan_video.export_to_video_atomic
        try:
            hunyuan_video.export_to_video_atomic = lambda frames, path, fps=24: path.write_bytes(b"mp4")
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / "outputs").mkdir()
                out = hunyuan_video.run_item(
                    _FakeHunyuan15Pipe(),
                    root,
                    {
                        "id": "hv15",
                        "model_id": "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v",
                        "prompt": "ocean waves",
                        "negative_prompt": "blurry",
                        "output_path": "outputs/hv15.mp4",
                        "tuning": {"width": 848, "height": 480, "num_frames": 5, "steps": 10},
                    },
                    [],
                    {},
                    lambda: False,
                    lambda *_a: None,
                )
                self.assertTrue(out.is_file())
                self.assertEqual(len(hv_calls), 1)
                self.assertEqual(hv_calls[0]["negative_prompt"], "blurry")
        finally:
            hunyuan_video.export_to_video_atomic = orig_export

    def test_on_progress_syncs_mps_per_step_cancels_and_marks_final_decode(self) -> None:
        import threading
        import types

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import worker.main as worker_main

        sync_calls: list[int] = []
        emitted: list[dict[str, object]] = []
        cancel_flag = threading.Event()

        class _FakeMps:
            def synchronize(self) -> None:
                sync_calls.append(1)

            def empty_cache(self) -> None:
                pass

        class _FakeBackendsMps:
            def is_available(self) -> bool:
                return True

        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(is_available=lambda: False),
            backends=types.SimpleNamespace(mps=_FakeBackendsMps()),
            mps=_FakeMps(),
        )

        class _FakeAdapter:
            def run_item(
                self,
                *,
                pipe,
                project_root,
                item,
                resolved_inputs,
                system,
                is_cancelled,
                on_progress,
            ):
                on_progress(1, 2, "Denoising 1/2")
                on_progress(2, 2, "Denoising 2/2")
                out = Path(project_root) / item["output_path"]
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(b"png")
                return out

        class _FakeManager:
            def acquire(self, *_args, **_kwargs):
                return object()

            def unload(self) -> None:
                pass

        orig_torch = sys.modules.get("torch")
        orig_get_adapter = worker_main.get_adapter
        orig_emit = worker_main.emit_event
        try:
            sys.modules["torch"] = fake_torch  # type: ignore[assignment]
            worker_main.get_adapter = lambda _name: _FakeAdapter()  # type: ignore[assignment]
            worker_main.emit_event = lambda payload: emitted.append(payload)  # type: ignore[assignment]

            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                worker_main.execute_run_item(
                    _FakeManager(),  # type: ignore[arg-type]
                    {
                        "id": 42,
                        "project_root": str(root),
                        "system": {"device": "auto"},
                        "item": {
                            "id": "img-1",
                            "adapter": "flux2_klein_kv",
                            "model_id": "black-forest-labs/FLUX.2-klein-base-9B",
                            "output_path": "outputs/img1.png",
                            "tuning": {},
                        },
                    },
                    cancel_flag,
                )

            # 2 per-step syncs + 1 sync in post-item cleanup_gpu() before empty_cache().
            self.assertEqual(len(sync_calls), 3)
            progress_events = [e for e in emitted if e.get("event") == "progress"]
            self.assertEqual(len(progress_events), 2)
            self.assertEqual(progress_events[0]["message"], "Denoising 1/2")
            self.assertEqual(progress_events[1]["message"], "Denoising 2/2 — decoding output...")

            # Verify cancellation raised immediately after MPS sync when cancel_flag is set.
            emitted.clear()
            sync_calls.clear()

            class _CancellingMps:
                def synchronize(self) -> None:
                    sync_calls.append(1)
                    cancel_flag.set()

                def empty_cache(self) -> None:
                    pass

            fake_torch.mps = _CancellingMps()
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                worker_main.execute_run_item(
                    _FakeManager(),  # type: ignore[arg-type]
                    {
                        "id": 43,
                        "project_root": str(root),
                        "system": {"device": "mps"},
                        "item": {
                            "id": "img-2",
                            "adapter": "flux2_klein_kv",
                            "model_id": "black-forest-labs/FLUX.2-klein-base-9B",
                            "output_path": "outputs/img2.png",
                            "tuning": {},
                        },
                    },
                    cancel_flag,
                )

            # 1 step sync (which triggers cancellation) + 1 sync in cleanup_gpu().
            self.assertEqual(len(sync_calls), 2)
            self.assertTrue(any(e.get("event") == "cancelled" for e in emitted))
            self.assertFalse(any(e.get("event") == "done" for e in emitted))
        finally:
            if orig_torch is None:
                sys.modules.pop("torch", None)
            else:
                sys.modules["torch"] = orig_torch
            worker_main.get_adapter = orig_get_adapter
            worker_main.emit_event = orig_emit

    def test_mps_apply_offload_maps_all_offload_modes_and_flux2_dev_stages_text_encoder(self) -> None:
        try:
            import torch
            from PIL import Image
        except Exception:
            self.skipTest("requires torch + Pillow")

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import apply_offload, release_pipeline_hooks
        from worker.adapters import flux2_dev

        # 1. On MPS, every offload mode except "none" must activate staged offloading instead of `pipe.to("mps")`.
        for mode in ("staged_unload", "sequential_cpu", "model_cpu", "group_leaf"):
            events: list[str] = []

            class _MpsPipe:
                model_cpu_offload_seq = "text_encoder->transformer->vae"
                text_encoder = object()
                transformer = object()
                vae = object()

                def __init__(self, log: list[str]) -> None:
                    self._log = log

                def enable_model_cpu_offload(self, device=None) -> None:
                    self._log.append(f"offload:{device}")

                def to(self, dev) -> None:
                    self._log.append(f"to:{dev}")

            apply_offload(_MpsPipe(events), torch, {"offload_mode": mode}, "mps")
            self.assertEqual(events, ["offload:mps"], f"offload_mode={mode} should stage on MPS")

        none_events: list[str] = []

        class _MpsNonePipe:
            model_cpu_offload_seq = "text_encoder->transformer->vae"

            def enable_model_cpu_offload(self, device=None) -> None:
                none_events.append(f"offload:{device}")

            def to(self, dev) -> None:
                none_events.append(f"to:{dev}")

        apply_offload(_MpsNonePipe(), torch, {"offload_mode": "none"}, "mps")
        self.assertEqual(none_events, ["to:mps"])

        # 2. FLUX.2-dev staged handle encodes prompt, frees Mistral-3 before loading 32B DiT,
        #    and caches prompt_embeds across identical prompts.
        import diffusers
        import transformers

        lifecycle: list[str] = []
        pipe_calls: list[dict[str, object]] = []

        class _FakeTe:
            def to(self, dev):
                lifecycle.append(f"te_to:{dev}")
                return self

        class _FakeDiffPipe:
            _execution_device = torch.device("cpu")

            def to(self, dev):
                lifecycle.append(f"pipe_to:{dev}")
                return self

            def __call__(self, **kwargs):
                pipe_calls.append(dict(kwargs))

                class _Out:
                    images = [Image.new("RGB", (16, 16), color=(10, 20, 30))]

                return _Out()

        class _FakeFlux2Pipeline:
            @staticmethod
            def _get_mistral_3_small_prompt_embeds(**kwargs):
                lifecycle.append(f"encode:{kwargs['prompt']}")
                return torch.zeros((1, 4, 8), dtype=torch.float32)

            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                lifecycle.append(
                    f"load_pipe:te={kwargs.get('text_encoder')}:tok={kwargs.get('tokenizer')}"
                )
                return _FakeDiffPipe()

        class _FakeMistral3:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                lifecycle.append(f"load_te:{kwargs.get('subfolder')}")
                return _FakeTe()

        class _FakeAutoProc:
            @classmethod
            def from_pretrained(cls, model_id, **kwargs):
                lifecycle.append(f"load_tok:{kwargs.get('subfolder')}")
                return object()

        orig_flux2 = diffusers.Flux2Pipeline
        orig_mistral = transformers.Mistral3ForConditionalGeneration
        orig_proc = transformers.AutoProcessor
        try:
            diffusers.Flux2Pipeline = _FakeFlux2Pipeline  # type: ignore[misc]
            transformers.Mistral3ForConditionalGeneration = _FakeMistral3  # type: ignore[misc]
            transformers.AutoProcessor = _FakeAutoProc  # type: ignore[misc]

            handle = flux2_dev.load_pipeline(
                "black-forest-labs/FLUX.2-dev",
                {
                    "device": "cpu",
                    "dtype": "float32",
                    "offload_mode": "staged_unload",
                    "precompute_and_unload_text_encoder": True,
                },
                {},
            )
            self.assertIsInstance(handle, flux2_dev._Flux2DevStagedHandle)
            self.assertEqual(lifecycle, [])  # Nothing heavy loaded until run_item stages them

            with tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / "outputs").mkdir()
                item = {
                    "id": "f2-1",
                    "model_id": "black-forest-labs/FLUX.2-dev",
                    "prompt": "editorial portrait",
                    "output_path": "outputs/f2_1.png",
                    "tuning": {"width": 64, "height": 64, "steps": 4, "seed": 1},
                }
                out1 = flux2_dev.run_item(
                    handle, root, item, [], {"device": "cpu"}, lambda: False, lambda *_a: None
                )
                self.assertTrue(out1.is_file())
                # Second run with same prompt reuses cached embeds AND resident diffusion pipe.
                item2 = dict(item, id="f2-2", output_path="outputs/f2_2.png")
                out2 = flux2_dev.run_item(
                    handle, root, item2, [], {"device": "cpu"}, lambda: False, lambda *_a: None
                )
                self.assertTrue(out2.is_file())

            self.assertEqual(
                lifecycle,
                [
                    "load_tok:tokenizer",
                    "load_te:text_encoder",
                    "te_to:cpu",
                    "encode:editorial portrait",
                    "load_pipe:te=None:tok=None",
                    "pipe_to:cpu",
                ],
            )
            self.assertEqual(len(pipe_calls), 2)
            self.assertIsNone(pipe_calls[0]["prompt"])
            self.assertIsNotNone(pipe_calls[0]["prompt_embeds"])

            release_pipeline_hooks(handle)
            self.assertIsNone(handle.pipe)
            self.assertEqual(len(handle._embed_cache), 0)
        finally:
            diffusers.Flux2Pipeline = orig_flux2  # type: ignore[misc]
            transformers.Mistral3ForConditionalGeneration = orig_mistral  # type: ignore[misc]
            transformers.AutoProcessor = orig_proc  # type: ignore[misc]

    def test_attach_stage_status_hooks_reports_wan_phases_once_and_cleans_up(self) -> None:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        from worker.common import attach_stage_status_hooks

        class _Hookable:
            def __init__(self) -> None:
                self.hooks: list[object] = []

            def register_forward_pre_hook(self, fn):
                self.hooks.append(fn)

                class _Handle:
                    def remove(self_h) -> None:
                        if fn in self.hooks:
                            self.hooks.remove(fn)

                return _Handle()

            def run(self) -> None:
                for fn in list(self.hooks):
                    fn(self, ())

        class _FakeVae:
            def __init__(self) -> None:
                self.encoder = _Hookable()
                self.decoder = _Hookable()

        class _FakeWanPipe:
            def __init__(self) -> None:
                self.text_encoder = _Hookable()
                self.transformer = _Hookable()
                self.transformer_2 = _Hookable()
                self.vae = _FakeVae()

        pipe = _FakeWanPipe()
        stages: list[tuple[str, str]] = []
        handles = attach_stage_status_hooks(pipe, lambda k, m: stages.append((k, m)))
        self.assertEqual(len(handles), 5)

        # Simulate Wan 2.2 A14B I2V flow: text -> vae.encode -> 3 transformer steps ->
        # 2 transformer_2 steps -> vae.decode.
        pipe.text_encoder.run()
        pipe.text_encoder.run()
        pipe.vae.encoder.run()
        pipe.transformer.run()
        pipe.transformer.run()
        pipe.transformer.run()
        pipe.transformer_2.run()
        pipe.transformer_2.run()
        pipe.vae.decoder.run()

        self.assertEqual(
            stages,
            [
                ("status", "Encoding prompt..."),
                ("status", "Encoding input frames (VAE)..."),
                ("status", "Starting denoising (staging model & compiling GPU kernels)..."),
                ("progress", "Switching to Low-Noise expert..."),
                ("progress", "Decoding output (VAE)..."),
            ],
        )

        for h in handles:
            h.remove()
        self.assertEqual(pipe.text_encoder.hooks, [])
        self.assertEqual(pipe.transformer.hooks, [])
        self.assertEqual(pipe.transformer_2.hooks, [])
        self.assertEqual(pipe.vae.encoder.hooks, [])
        self.assertEqual(pipe.vae.decoder.hooks, [])

    def test_mlx_routing_never_hijacks_gguf_or_standard_repos_and_rocm_blocks_bnb(self) -> None:
        from unittest import mock

        from worker.common import attach_transformer_step_hooks, resolve_bnb_nf4, seed_all_devices
        from worker.lora_train import detect_trainer_family
        from worker.mlx_runtime import should_use_mlx

        mlx_sys = {"device": "mlx", "quantization": "mlx_4bit"}
        # GGUF repos/files must never route into mflux.
        self.assertFalse(should_use_mlx("unsloth/Qwen-Image-Edit-2511-GGUF", mlx_sys))
        self.assertFalse(
            should_use_mlx(
                "black-forest-labs/flux-3-image-klein",
                mlx_sys,
                tuning={"gguf_file": "flux3-Q4_K_M.gguf"},
            )
        )
        # With require_mlx_repo=True, standard PyTorch/Diffusers audio/video repos must NOT hijack.
        self.assertFalse(
            should_use_mlx(
                "stabilityai/stable-audio-open-1.0",
                mlx_sys,
                require_mlx_repo=True,
            )
        )
        self.assertFalse(
            should_use_mlx(
                "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
                mlx_sys,
                require_mlx_repo=True,
            )
        )
        # LoRA trainer rejects MLX repos.
        self.assertIsNone(detect_trainer_family("mflux-community/FLUX.2-klein-9B-mlx-4bit"))

        # AMD ROCm (`device="cuda"` with `torch.version.hip`) must disable bitsandbytes NF4.
        fake_torch = mock.MagicMock()
        fake_torch.version.hip = "6.2.0"
        fake_torch.cuda.is_available.return_value = True
        fake_torch.backends.mps.is_available.return_value = True
        with mock.patch.dict("sys.modules", {"torch": fake_torch}):
            self.assertFalse(
                resolve_bnb_nf4({"quantization": "bnb_nf4"}, "cuda", "black-forest-labs/FLUX.1-dev")
            )
            with self.assertRaises(RuntimeError):
                resolve_bnb_nf4(
                    {"quantization": "none"},
                    "cuda",
                    "diffusers/FLUX.2-dev-bnb-4bit",
                    pre_4bit=True,
                )
        seed_all_devices(fake_torch, 123)
        fake_torch.manual_seed.assert_called_once_with(123)
        fake_torch.cuda.manual_seed_all.assert_called_once_with(123)
        fake_torch.mps.manual_seed.assert_called_once_with(123)

        # Shared transformer step hook emits step progress and removes cleanly.
        class _Tx:
            def __init__(self) -> None:
                self.pre: list[Any] = []
                self.post: list[Any] = []

            def register_forward_pre_hook(self, fn: Any) -> Any:
                self.pre.append(fn)
                return mock.MagicMock(remove=lambda: self.pre.remove(fn))

            def register_forward_hook(self, fn: Any) -> Any:
                self.post.append(fn)
                return mock.MagicMock(remove=lambda: self.post.remove(fn))

            def step(self) -> None:
                for f in list(self.pre):
                    f(self, ())
                for f in list(self.post):
                    f(self, (), None)

        from types import SimpleNamespace

        tx = _Tx()
        fake_pipe = SimpleNamespace(transformer=tx)
        seen: list[tuple[int, int, str]] = []
        hs = attach_transformer_step_hooks(
            fake_pipe,
            2,
            "MiniMax-H3",
            lambda s, t, m: seen.append((s, t, m)),
            lambda: False,
            fake_torch,
        )
        tx.step()
        tx.step()
        for h in hs:
            h.remove()
        self.assertEqual([x[0] for x in seen], [1, 2])
        self.assertEqual(tx.pre, [])
        self.assertEqual(tx.post, [])

    def test_worker_handles_invalid_json_unknown_op_and_supervise_script(self) -> None:
        raw_input = "\n".join(
            [
                "{not valid json",
                json.dumps({"op": "bogus_op", "id": 77}),
                json.dumps({"op": "shutdown"}),
            ]
        ) + "\n"
        proc = subprocess.run(
            [sys.executable, "-u", str(WORKER_MAIN)],
            input=raw_input,
            capture_output=True,
            text=True,
            timeout=15,
            check=True,
        )
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        msgs = [e.get("message", "") for e in events if e.get("event") == "error"]
        self.assertTrue(any("invalid JSON" in m for m in msgs), msgs)
        self.assertTrue(any("unknown op" in m for m in msgs), msgs)

        # Verify worker/supervise.py runs a child command with an open parent pipe and exits 0.
        sup_script = Path(__file__).resolve().parent.parent / "supervise.py"
        with subprocess.Popen(
            [sys.executable, "-u", str(sup_script), "--", sys.executable, "-c", "import sys; sys.exit(0)"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as sup_proc:
            rc = sup_proc.wait(timeout=10)
            sup_err = sup_proc.stderr.read() if sup_proc.stderr else ""
        self.assertEqual(rc, 0, sup_err)

    def test_worker_modules_have_no_undefined_names_broken_imports_or_shadowed_locals(self) -> None:
        import ast
        import builtins
        import importlib

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))

        builtin_names = set(dir(builtins)) | {
            "__file__",
            "__name__",
            "__doc__",
            "__package__",
            "__spec__",
            "__cached__",
            "__all__",
            "__loader__",
        }

        def resolve_star(rel_path: Path, node: ast.ImportFrom) -> set[str]:
            pkg_parts = list(rel_path.with_suffix("").parts)[:-1]
            if node.level > 0:
                base = pkg_parts[: len(pkg_parts) - node.level + 1]
                mod_name = ".".join(base + ([node.module] if node.module else []))
            else:
                mod_name = node.module or ""
            mod = importlib.import_module(mod_name)
            if hasattr(mod, "__all__"):
                return set(mod.__all__)
            return {k for k in dir(mod) if not k.startswith("_")}

        class ScopeChecker(ast.NodeVisitor):
            def __init__(self, rel_path: Path, future_ann: bool) -> None:
                self.rel_path = rel_path
                self.future_ann = future_ann
                self.scopes: list[set[str]] = [set(builtin_names)]
                self.undefined: list[tuple[int, str]] = []

            def define(self, name: str) -> None:
                self.scopes[-1].add(name)

            def collect_targets(self, node: ast.AST) -> None:
                if isinstance(node, ast.Name):
                    self.define(node.id)
                elif isinstance(node, (ast.Tuple, ast.List)):
                    for elt in node.elts:
                        self.collect_targets(elt)
                elif isinstance(node, ast.Starred):
                    self.collect_targets(node.value)

            def collect_defs(self, stmts: list[ast.stmt]) -> None:
                for n in stmts:
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        self.define(n.name)
                    elif isinstance(n, ast.Import):
                        for a in n.names:
                            self.define(a.asname or a.name.split(".")[0])
                    elif isinstance(n, ast.ImportFrom):
                        for a in n.names:
                            if a.name == "*":
                                for sym in resolve_star(self.rel_path, n):
                                    self.define(sym)
                            else:
                                self.define(a.asname or a.name)
                    elif isinstance(n, ast.Assign):
                        for t in n.targets:
                            self.collect_targets(t)
                    elif isinstance(n, ast.AnnAssign) and n.target:
                        self.collect_targets(n.target)
                    elif isinstance(n, ast.AugAssign):
                        self.collect_targets(n.target)
                    elif isinstance(n, (ast.For, ast.AsyncFor)):
                        self.collect_targets(n.target)
                        self.collect_defs(n.body)
                        self.collect_defs(n.orelse)
                    elif isinstance(n, (ast.With, ast.AsyncWith)):
                        for item in n.items:
                            if item.optional_vars:
                                self.collect_targets(item.optional_vars)
                        self.collect_defs(n.body)
                    elif isinstance(n, (ast.If, ast.While)):
                        self.collect_defs(n.body)
                        self.collect_defs(n.orelse)
                    elif isinstance(n, ast.Try) or (
                        hasattr(ast, "TryStar") and isinstance(n, ast.TryStar)
                    ):
                        self.collect_defs(n.body)
                        for h in n.handlers:
                            if h.name:
                                self.define(h.name)
                            self.collect_defs(h.body)
                        self.collect_defs(n.orelse)
                        self.collect_defs(n.finalbody)
                    elif isinstance(n, (ast.Global, ast.Nonlocal)):
                        for name in n.names:
                            self.define(name)
                    elif hasattr(ast, "Match") and isinstance(n, ast.Match):
                        for case in n.cases:
                            self.collect_defs(case.body)

            def check(self, tree: ast.Module) -> None:
                self.collect_defs(tree.body)
                for stmt in tree.body:
                    self.visit(stmt)

            def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
                for d in node.decorator_list:
                    self.visit(d)
                for d in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
                    self.visit(d)
                if not self.future_ann:
                    if node.returns:
                        self.visit(node.returns)
                    for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
                        if a.annotation:
                            self.visit(a.annotation)
                new_scope = {
                    a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                }
                if node.args.vararg:
                    new_scope.add(node.args.vararg.arg)
                if node.args.kwarg:
                    new_scope.add(node.args.kwarg.arg)
                self.scopes.append(new_scope)
                self.collect_defs(node.body)
                for stmt in node.body:
                    self.visit(stmt)
                self.scopes.pop()

            visit_AsyncFunctionDef = visit_FunctionDef

            def visit_ClassDef(self, node: ast.ClassDef) -> None:
                for d in node.decorator_list:
                    self.visit(d)
                for b in node.bases:
                    self.visit(b)
                for k in node.keywords:
                    self.visit(k.value)
                self.scopes.append(set())
                self.collect_defs(node.body)
                for stmt in node.body:
                    self.visit(stmt)
                self.scopes.pop()

            def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
                if not self.future_ann and node.annotation:
                    self.visit(node.annotation)
                if node.value:
                    self.visit(node.value)

            def visit_Lambda(self, node: ast.Lambda) -> None:
                for d in node.args.defaults + [x for x in node.args.kw_defaults if x is not None]:
                    self.visit(d)
                new_scope = {
                    a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs
                }
                if node.args.vararg:
                    new_scope.add(node.args.vararg.arg)
                if node.args.kwarg:
                    new_scope.add(node.args.kwarg.arg)
                self.scopes.append(new_scope)
                self.visit(node.body)
                self.scopes.pop()

            def _visit_comp(self, generators: list[ast.comprehension], exprs: list[ast.expr]) -> None:
                self.scopes.append(set())
                for idx, g in enumerate(generators):
                    if idx == 0:
                        cur = self.scopes.pop()
                        self.visit(g.iter)
                        self.scopes.append(cur)
                    else:
                        self.visit(g.iter)
                    self.collect_targets(g.target)
                    for if_ in g.ifs:
                        self.visit(if_)
                for expr in exprs:
                    self.visit(expr)
                self.scopes.pop()

            def visit_ListComp(self, node: ast.ListComp) -> None:
                self._visit_comp(node.generators, [node.elt])

            def visit_SetComp(self, node: ast.SetComp) -> None:
                self._visit_comp(node.generators, [node.elt])

            def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
                self._visit_comp(node.generators, [node.elt])

            def visit_DictComp(self, node: ast.DictComp) -> None:
                self._visit_comp(node.generators, [node.key, node.value])

            def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
                self.visit(node.value)
                self.scopes[-1].add(node.target.id)
                if len(self.scopes) >= 2:
                    self.scopes[-2].add(node.target.id)

            def visit_Name(self, node: ast.Name) -> None:
                if isinstance(node.ctx, ast.Load) and not any(node.id in s for s in self.scopes):
                    self.undefined.append((node.lineno, node.id))

        undefined_hits: list[str] = []
        broken_imports: list[str] = []
        shadowed_locals: list[str] = []
        worker_dir = REPO_ROOT / "worker"

        for abs_path in sorted(worker_dir.rglob("*.py")):
            if "tests" in abs_path.parts:
                continue
            rel_path = abs_path.relative_to(REPO_ROOT)
            tree = ast.parse(abs_path.read_text(encoding="utf-8"), filename=str(rel_path))
            future_ann = any(
                isinstance(n, ast.ImportFrom)
                and n.module == "__future__"
                and any(a.name == "annotations" for a in n.names)
                for n in tree.body
            )
            checker = ScopeChecker(rel_path, future_ann)
            checker.check(tree)
            for ln, name in sorted(set(checker.undefined)):
                undefined_hits.append(f"{rel_path}:{ln}: undefined `{name}`")

            pkg_parts = list(rel_path.with_suffix("").parts)[:-1]
            mod_imports: set[str] = set()
            for n in tree.body:
                if isinstance(n, ast.Import):
                    for a in n.names:
                        mod_imports.add(a.asname or a.name.split(".")[0])
                elif isinstance(n, ast.ImportFrom):
                    for a in n.names:
                        if a.name != "*":
                            mod_imports.add(a.asname or a.name)

            for n in ast.walk(tree):
                if isinstance(n, ast.ImportFrom):
                    if n.level > 0:
                        base = pkg_parts[: len(pkg_parts) - n.level + 1]
                        mod_name = ".".join(base + ([n.module] if n.module else []))
                    else:
                        mod_name = n.module or ""
                    if mod_name == "worker" or mod_name.startswith("worker."):
                        mod = importlib.import_module(mod_name)
                        for alias in n.names:
                            if alias.name != "*" and not hasattr(mod, alias.name):
                                broken_imports.append(
                                    f"{rel_path}:{n.lineno}: `{mod_name}` missing `{alias.name}`"
                                )
                    elif mod_name in (
                        "common",
                        "mlx_runtime",
                        "adapters",
                        "core",
                        "mlx",
                        "lora_train",
                        "postprocess",
                        "character",
                    ):
                        broken_imports.append(
                            f"{rel_path}:{n.lineno}: bare non-worker import `{mod_name}`"
                        )

                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for sub in ast.walk(n):
                        if sub is n:
                            continue
                        if isinstance(sub, (ast.Import, ast.ImportFrom)):
                            names = [
                                a.asname or a.name.split(".")[0]
                                for a in sub.names
                                if a.name != "*"
                            ]
                            for name in names:
                                if name in mod_imports:
                                    shadowed_locals.append(
                                        f"{rel_path}:{sub.lineno}: `{name}` shadows module import in `{n.name}`"
                                    )

        self.assertEqual(undefined_hits, [], "\n".join(undefined_hits))
        self.assertEqual(broken_imports, [], "\n".join(broken_imports))
        self.assertEqual(shadowed_locals, [], "\n".join(shadowed_locals))

    def test_split_core_mlx_and_ltx_paths_execute_without_name_or_unbound_errors(self) -> None:
        import types
        from unittest import mock

        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))

        from worker import common, mlx_runtime
        from worker.adapters import ltx_video

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # 1. `_publish_file_atomic` must import & call `atomic_temp_path` cleanly (stdlib-only).
            src_tmp = root / "src.bin"
            dst_tmp = root / "out" / "dst.bin"
            src_tmp.write_bytes(b"first")
            mlx_runtime._publish_file_atomic(src_tmp, dst_tmp, "mlxtest")
            self.assertEqual(dst_tmp.read_bytes(), b"first")
            self.assertFalse(src_tmp.exists())
            src_tmp.write_bytes(b"second")
            mlx_runtime._publish_file_atomic(src_tmp, dst_tmp, "mlxtest")
            self.assertEqual(dst_tmp.read_bytes(), b"second")

            try:
                import numpy as np
                from PIL import Image
            except ImportError as exc:
                self.skipTest(f"Pillow/numpy unavailable: {exc}")

            # 2. `load_image_or_video_frame` & `load_reference_image` must resolve `_VIDEO_EXTENSIONS`.
            ref_png = root / "ref.png"
            Image.new("RGB", (67, 51), (120, 140, 160)).save(ref_png)
            raw_img = common.load_image_or_video_frame(ref_png, size=None, which="last")
            self.assertEqual(raw_img.size, (67, 51))
            ref_img = common.load_reference_image(ref_png, max_dim=48, align=16)
            self.assertEqual(ref_img.mode, "RGB")
            self.assertEqual(ref_img.size[0] % 16, 0)
            self.assertEqual(ref_img.size[1] % 16, 0)

            # 3. `run_mflux_image` with a reference image must execute `finally: shutil.rmtree(...)`.
            class _FakeMfluxModel:
                def generate_image(self, **_kwargs):
                    return types.SimpleNamespace(image=Image.new("RGB", (32, 32), (10, 20, 30)))

            handle = mlx_runtime.MlxPipelineHandle(
                backend="mflux",
                family="flux2_klein_kv",
                model_id="mflux-community/flux2-klein-9b-mflux-q8",
                system={"device": "mps", "quantization": "none"},
                tuning={"width": 32, "height": 32, "steps": 4, "seed": 1},
                model=_FakeMfluxModel(),
            )
            mlx_item = {
                "prompt": "test cat",
                "output_path": "outputs/mlx.png",
                "tuning": {"width": 32, "height": 32, "steps": 4, "seed": 1},
            }
            mlx_out = mlx_runtime.run_mflux_image(
                handle,
                root,
                mlx_item,
                [{"path": "ref.png", "role": "reference"}],
                {"device": "mps", "quantization": "none"},
                lambda: False,
                lambda *_a: None,
            )
            self.assertTrue(Path(mlx_out).is_file())

            # 4. `MlxSeedVr2Upscaler` must resolve `is_mlx_repo_id`, `resolve_mlx_quant_bits`, `_extract_pil_image`.
            fake_seed_init_kwargs: dict[str, object] = {}

            class _FakeSeedVR2:
                def __init__(self, **kwargs):
                    fake_seed_init_kwargs.update(kwargs)

                def generate_image(self, **_kwargs):
                    return types.SimpleNamespace(image=Image.new("RGB", (32, 32), (40, 50, 60)))

            class _FakeModelConfig:
                @staticmethod
                def seedvr2_3b():
                    return "cfg-3b"

            fake_seed_mod = types.ModuleType("mflux.models.seedvr2")
            fake_seed_mod.SeedVR2 = _FakeSeedVR2
            fake_cfg_mod = types.ModuleType("mflux.models.common.config")
            fake_cfg_mod.ModelConfig = _FakeModelConfig
            fake_modules = {
                "mflux": types.ModuleType("mflux"),
                "mflux.models": types.ModuleType("mflux.models"),
                "mflux.models.seedvr2": fake_seed_mod,
                "mflux.models.common": types.ModuleType("mflux.models.common"),
                "mflux.models.common.config": fake_cfg_mod,
            }
            # Patch `configure_mlx_memory`/`cleanup_mlx` directly instead of replacing
            # `sys.modules["mlx.core"]` (re-importing native MLX via nanobind aborts).
            import contextlib

            @contextlib.contextmanager
            def _patch_only(overrides: dict[str, object]):
                missing = object()
                saved = {k: sys.modules.get(k, missing) for k in overrides}
                sys.modules.update(overrides)
                try:
                    yield
                finally:
                    for k, prev in saved.items():
                        if prev is missing:
                            sys.modules.pop(k, None)
                        else:
                            sys.modules[k] = prev  # type: ignore[assignment]

            with (
                _patch_only(fake_modules),
                mock.patch("worker.mlx.seedvr2.require_mlx_core", lambda: None),
                mock.patch("worker.mlx.seedvr2.configure_mlx_memory", lambda _s: None),
                mock.patch("worker.mlx.seedvr2.cleanup_mlx", lambda: None),
            ):
                upscaler = mlx_runtime.MlxSeedVr2Upscaler(
                    {"device": "mps", "quantization": "none"},
                    custom_repo="mflux-community/seedvr2-3b-q8",
                )
                self.assertEqual(fake_seed_init_kwargs.get("model_path"), "mflux-community/seedvr2-3b-q8")
                in_frame = np.zeros((16, 16, 3), dtype=np.uint8)
                out_frames = upscaler.process_video_frames(
                    [in_frame],
                    32,
                    32,
                    is_cancelled=lambda: False,
                    on_progress=lambda *_a: None,
                )
                self.assertEqual(len(out_frames), 1)
                self.assertEqual(out_frames[0].shape, (32, 32, 3))

            # 5. `ltx_video.run_item` with `(video_arr, audio_arr)` and `drop_first_frame=False`
            #    must not hit `UnboundLocalError: atomic_temp_path`.
            fake_torch = types.ModuleType("torch")

            class _FakeCtx:
                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return False

            class _FakeGen:
                def manual_seed(self, _s):
                    return self

            fake_torch.inference_mode = lambda: _FakeCtx()
            fake_torch.Generator = lambda _dev: _FakeGen()
            fake_torch.float32 = "float32"

            class _FakeLtxPipe:
                vocoder = types.SimpleNamespace(config=types.SimpleNamespace(output_sampling_rate=24000))

                def __call__(self, **_kwargs):
                    vid = np.zeros((1, 2, 16, 16, 3), dtype=np.uint8)
                    aud = np.zeros((1, 2, 1000), dtype=np.float32)
                    return (vid, aud)

            def _fake_encode_video(_vid, *, fps, audio, audio_sample_rate, output_path):
                _ = (fps, audio, audio_sample_rate)
                Path(output_path).write_bytes(b"fake-ltx2-mp4")

            fake_export_mod = types.ModuleType("diffusers.pipelines.ltx2.export_utils")
            fake_export_mod.encode_video = _fake_encode_video
            fake_diffusers_utils = types.ModuleType("diffusers.utils")
            fake_diffusers_utils.export_to_video = lambda *_a, **_kw: None
            ltx_modules = {
                "torch": fake_torch,
                "diffusers": types.ModuleType("diffusers"),
                "diffusers.utils": fake_diffusers_utils,
                "diffusers.pipelines": types.ModuleType("diffusers.pipelines"),
                "diffusers.pipelines.ltx2": types.ModuleType("diffusers.pipelines.ltx2"),
                "diffusers.pipelines.ltx2.export_utils": fake_export_mod,
            }
            with _patch_only(ltx_modules):
                ltx_out = ltx_video.run_item(
                    _FakeLtxPipe(),
                    root,
                    {
                        "model_id": "Lightricks/LTX-2.5-Diffusers",
                        "prompt": "ocean waves",
                        "output_path": "outputs/ltx2.mp4",
                        "tuning": {
                            "width": 64,
                            "height": 64,
                            "num_frames": 9,
                            "fps": 24,
                            "steps": 4,
                            "seed": 7,
                            "drop_first_frame": False,
                        },
                    },
                    [],
                    {"device": "cpu", "dtype": "float32"},
                    lambda: False,
                    lambda *_a: None,
                )
                self.assertEqual(Path(ltx_out).read_bytes(), b"fake-ltx2-mp4")

    def test_mlx_core_import_failure_latches_and_blocks_reimport(self) -> None:
        import builtins
        import platform
        from unittest import mock

        from worker.adapters import mlx_audio as mlx_audio_adapter
        from worker.mlx import env as mlx_env
        from worker.mlx.image import load_mflux_pipeline
        from worker.mlx.seedvr2 import MlxSeedVr2Upscaler
        from worker.mlx.video import load_mlx_video_pipeline

        real_import = builtins.__import__
        import_calls: list[str] = []

        class _ModulesView(dict):
            """Dict view hiding `mlx.core` without evicting a real loaded native module."""

            def __init__(self, base: dict[str, object]) -> None:
                super().__init__(base)

            def get(self, key: str, default: object = None) -> object:
                if key == "mlx.core":
                    return default
                return super().get(key, default)

        def _failing_import(name: str, globals_=None, locals_=None, fromlist=(), level: int = 0):
            if name == "mlx.core" or name in ("mflux", "mlx_video", "mlx_audio", "diffusionkit"):
                import_calls.append(name)
            if name == "mlx.core":
                raise ImportError("[metal::load_device] No Metal device available")
            if name.startswith("mlx_audio") or name in ("mflux", "mlx_video", "diffusionkit"):
                import_calls.append(f"unexpected:{name}")
                raise AssertionError(f"must not import {name} after mlx.core failed")
            return real_import(name, globals_, locals_, fromlist, level)

        saved_err = mlx_env._MLX_CORE_FAILED_ERROR
        saved_platform = mlx_env.sys.platform
        saved_machine = platform.machine
        fake_sys = type(
            "_FakeSys",
            (),
            {
                "platform": "darwin",
                "modules": _ModulesView(sys.modules),
                "stderr": sys.stderr,
                "executable": sys.executable,
            },
        )()

        try:
            mlx_env._MLX_CORE_FAILED_ERROR = None
            with (
                mock.patch.object(mlx_env, "sys", fake_sys),
                mock.patch.object(platform, "machine", lambda: "arm64"),
                mock.patch.object(mlx_audio_adapter.sys, "platform", "darwin"),
                mock.patch.object(builtins, "__import__", _failing_import),
            ):
                # First call attempts `mlx.core` once and latches the failure.
                self.assertIsNone(mlx_env.try_import_mlx_core())
                self.assertEqual(import_calls, ["mlx.core"])
                self.assertIn("No Metal device available", mlx_env.mlx_core_error() or "")

                # Subsequent checks/config calls must NOT attempt a second `import mlx.core`.
                self.assertIsNone(mlx_env.try_import_mlx_core())
                self.assertFalse(mlx_env.is_mlx_available())
                self.assertEqual(
                    mlx_env.configure_mlx_memory({"mlx_cache_limit_gb": 4.0, "mlx_wired_limit_gb": 8.0}),
                    {"cache_limit_bytes": None, "wired_limit_bytes": None},
                )
                self.assertEqual(import_calls, ["mlx.core"])

                # Entry points must fail fast with cached error without importing MLX packages.
                with self.assertRaises(RuntimeError) as img_exc:
                    load_mflux_pipeline("flux2_klein_kv", "mflux-community/FLUX.2-klein-9B-mlx-8bit", {}, {})
                self.assertIn("No Metal device available", str(img_exc.exception))

                with self.assertRaises(RuntimeError) as vid_exc:
                    load_mlx_video_pipeline("ltx_video", "mlx-community/LTX-2-dev-bf16", {}, {})
                self.assertIn("No Metal device available", str(vid_exc.exception))

                with self.assertRaises(RuntimeError) as aud_exc:
                    mlx_audio_adapter.load_pipeline("mlx-community/Kokoro-82M-bf16", {}, {})
                self.assertIn("No Metal device available", str(aud_exc.exception))

                # SeedVR2 must propagate ImportError so DiffusionVideoUpscaler falls back to Diffusers.
                with self.assertRaises(ImportError) as sr_exc:
                    MlxSeedVr2Upscaler({"device": "mps"})
                self.assertIn("No Metal device available", str(sr_exc.exception))

                # Total import attempts across everything remain strictly 1.
                self.assertEqual(import_calls, ["mlx.core"])
        finally:
            mlx_env._MLX_CORE_FAILED_ERROR = saved_err
            mlx_env.sys.platform = saved_platform
            platform.machine = saved_machine

    def test_resolve_optimal_memory_fraction_dynamic_cuda_and_mps(self) -> None:
        from types import SimpleNamespace
        from worker.common import resolve_optimal_memory_fraction

        def _fake_cuda_torch(vram_gib: int) -> Any:
            return SimpleNamespace(
                cuda=SimpleNamespace(
                    is_available=lambda: True,
                    get_device_properties=lambda _idx: SimpleNamespace(
                        total_memory=vram_gib * (1024**3)
                    ),
                )
            )

        # Explicit user override always wins on CUDA and MPS.
        self.assertAlmostEqual(
            resolve_optimal_memory_fraction(
                _fake_cuda_torch(80), {"cuda_memory_fraction": 0.75}, "cuda"
            )
            or 0.0,
            0.75,
        )

        # Auto (None) scales up with discrete CUDA VRAM tier instead of hardcoding 0.92.
        self.assertAlmostEqual(
            resolve_optimal_memory_fraction(_fake_cuda_torch(8), {}, "cuda") or 0.0, 0.90
        )
        self.assertAlmostEqual(
            resolve_optimal_memory_fraction(_fake_cuda_torch(12), {}, "cuda") or 0.0, 0.92
        )
        self.assertAlmostEqual(
            resolve_optimal_memory_fraction(_fake_cuda_torch(24), {}, "cuda") or 0.0, 0.94
        )
        self.assertAlmostEqual(
            resolve_optimal_memory_fraction(_fake_cuda_torch(48), {}, "cuda") or 0.0, 0.96
        )
        self.assertAlmostEqual(
            resolve_optimal_memory_fraction(_fake_cuda_torch(80), {}, "cuda") or 0.0, 0.97
        )

        # Apple Silicon MPS dynamically bounds Metal working set while protecting OS headroom.
        def _fake_mps_torch(rec_gib: int) -> Any:
            return SimpleNamespace(
                mps=SimpleNamespace(recommended_max_memory=lambda: rec_gib * (1024**3))
            )

        # 128 GB Mac (96 GB Metal working set) -> 0.90 of working set (~86.4 GB), well under 108.8 GB ceiling.
        frac_128 = resolve_optimal_memory_fraction(
            _fake_mps_torch(96), {}, "mps", host_ram_bytes=128 * (1024**3)
        )
        self.assertAlmostEqual(frac_128 or 0.0, 0.90, places=3)

        # If user raised `iogpu.wired_limit_mb` to 120 GB on a 128 GB Mac, dynamic cap clamps
        # so at least ~19.2 GB remains reserved for macOS!
        frac_raised = resolve_optimal_memory_fraction(
            _fake_mps_torch(120), {}, "mps", host_ram_bytes=128 * (1024**3)
        )
        self.assertIsNotNone(frac_raised)
        self.assertLessEqual((frac_raised or 1.0) * 120.0, 109.5)

        # 16 GB Mac (12 GB Metal working set) -> conservative 0.80 (~9.6 GB Metal, 6.4 GB OS).
        frac_16 = resolve_optimal_memory_fraction(
            _fake_mps_torch(12), {}, "mps", host_ram_bytes=16 * (1024**3)
        )
        self.assertAlmostEqual(frac_16 or 0.0, 0.80, places=3)

    def test_disk_staged_evict_and_materialize_with_real_torch(self) -> None:
        try:
            import torch
            import torch.nn as nn
        except ImportError:
            self.skipTest("torch not installed in bare stdlib test env")

        from worker.common import (
            enable_mps_staged_offload,
            evict_module_to_meta,
            release_pipeline_hooks,
        )

        class _BigBlock(nn.Module):
            def __init__(self, scale: float) -> None:
                super().__init__()
                self.lin = nn.Linear(256, 256, bias=False)
                with torch.no_grad():
                    self.lin.weight.fill_(scale)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                return self.lin(x)

        class _DummyPipe:
            def __init__(self) -> None:
                self.text_encoder = _BigBlock(0.5)
                self.transformer = _BigBlock(2.0)
                self.vae = _BigBlock(1.0)
                self.components = {
                    "text_encoder": self.text_encoder,
                    "transformer": self.transformer,
                    "vae": self.vae,
                }

        def _resident_bytes(mod: nn.Module) -> int:
            return sum(
                p.numel() * p.element_size()
                for p in mod.parameters()
                if p.device.type != "meta"
            )

        pipe = _DummyPipe()
        # Attach reload specs matching `staged_from_pretrained` (and test eviction + reload).
        pipe._ligma_staged_specs = {
            "text_encoder": lambda: _BigBlock(0.5),
            "transformer": lambda: _BigBlock(2.0),
            "vae": lambda: _BigBlock(1.0),
        }
        evict_module_to_meta(pipe.text_encoder, torch, staged_device=torch.device("cpu"))
        evict_module_to_meta(pipe.transformer, torch, staged_device=torch.device("cpu"))
        evict_module_to_meta(pipe.vae, torch, staged_device=torch.device("cpu"))
        self.assertEqual(_resident_bytes(pipe.text_encoder), 0)
        self.assertEqual(_resident_bytes(pipe.transformer), 0)
        self.assertEqual(_resident_bytes(pipe.vae), 0)

        enable_mps_staged_offload(
            pipe,
            torch,
            target_device="cpu",
            system={"offload_mode": "staged_unload", "precompute_and_unload_text_encoder": True},
        )
        try:
            x = torch.ones(1, 256)
            # Stage 1: text_encoder materializes; transformer & vae stay at 0 bytes.
            y1 = pipe.text_encoder(x)
            self.assertGreater(_resident_bytes(pipe.text_encoder), 0)
            self.assertEqual(_resident_bytes(pipe.transformer), 0)
            self.assertAlmostEqual(float(y1[0, 0]), 128.0, places=2)

            # Stage 2: transformer materializes AND evicts text_encoder back to 0 bytes!
            y2 = pipe.transformer(x)
            self.assertEqual(_resident_bytes(pipe.text_encoder), 0)
            self.assertGreater(_resident_bytes(pipe.transformer), 0)
            self.assertAlmostEqual(float(y2[0, 0]), 512.0, places=2)

            # Stage 3: mark transformer dirty (simulating LoRA fusion) and activate VAE ->
            # transformer spills to temp disk and evicts to 0 bytes; re-activating transformer
            # restores the exact modified weights from disk!
            with torch.no_grad():
                pipe.transformer.lin.weight.fill_(3.0)
            pipe.transformer._ligma_staged_dirty = True
            _ = pipe.vae(x)
            self.assertEqual(_resident_bytes(pipe.transformer), 0)
            self.assertGreater(_resident_bytes(pipe.vae), 0)

            y3 = pipe.transformer(x)
            self.assertEqual(_resident_bytes(pipe.vae), 0)
            self.assertAlmostEqual(float(y3[0, 0]), 768.0, places=2)
        finally:
            release_pipeline_hooks(pipe)

    def test_run_modular_pipeline_staged_never_holds_two_heavy_components(self) -> None:
        try:
            import torch
            import torch.nn as nn
            from diffusers.modular_pipelines.modular_pipeline import PipelineState
        except ImportError:
            self.skipTest("torch/diffusers not installed in bare stdlib test env")

        from types import SimpleNamespace
        from worker.common import run_modular_pipeline_staged

        max_concurrent_heavy = [0]
        events: list[str] = []

        class _FakeComp(nn.Module):
            def __init__(self, name: str) -> None:
                super().__init__()
                self.name = name
                self.w = nn.Parameter(torch.ones(4))

        class _FakeBlock:
            def __init__(self, name: str, comps: list[str], fn: Any) -> None:
                self.name = name
                self.expected_components = [SimpleNamespace(name=c) for c in comps]
                self.inputs = [SimpleNamespace(name="prompt", default=None, kwargs_type=None)]
                self._fn = fn

            def __call__(self, pipe: Any, state: PipelineState) -> tuple[Any, PipelineState]:
                loaded_heavy = [
                    n for n in ("text_encoder", "transformer", "vae", "audio_vae")
                    if getattr(pipe, n, None) is not None
                ]
                max_concurrent_heavy[0] = max(max_concurrent_heavy[0], len(loaded_heavy))
                events.append(f"run:{self.name}:loaded={','.join(sorted(loaded_heavy))}")
                self._fn(pipe, state)
                return pipe, state

        class _FakeModularPipe:
            def __init__(self) -> None:
                self.text_encoder = None
                self.transformer = None
                self.vae = None
                self.audio_vae = None
                self.components: dict[str, Any] = {}
                self._component_specs = {
                    n: SimpleNamespace(
                        default_creation_method="from_pretrained",
                        pretrained_model_name_or_path="fake/repo",
                    )
                    for n in ("text_encoder", "transformer", "vae", "audio_vae")
                }
                self._blocks = SimpleNamespace(
                    inputs=[SimpleNamespace(name="prompt", default=None, kwargs_type=None)],
                    sub_blocks={
                        "text_encoder": _FakeBlock(
                            "text_encoder",
                            ["text_encoder"],
                            lambda _p, st: st.set("prompt_embeds", torch.ones(1, 4)),
                        ),
                        "denoise.prepare_latents": _FakeBlock(
                            "denoise.prepare_latents",
                            [],
                            lambda _p, st: st.set("latents", torch.ones(1, 4)),
                        ),
                        "denoise.denoise": _FakeBlock(
                            "denoise.denoise",
                            ["transformer"],
                            lambda _p, st: st.set("audio_latents", torch.ones(1, 2, 4)),
                        ),
                        "decode.video": _FakeBlock(
                            "decode.video",
                            ["vae"],
                            lambda _p, st: st.set("videos", [["frame0"]]),
                        ),
                        "decode.audio": _FakeBlock(
                            "decode.audio",
                            ["audio_vae"],
                            lambda _p, st: (
                                st.set("audio", torch.zeros(1, 2, 16)),
                                st.set("sampling_rate", 32000),
                            ),
                        ),
                    },
                )

            def load_components(self, names: list[str] | str | None = None, **_kw: Any) -> None:
                for n in ([names] if isinstance(names, str) else list(names or [])):
                    c = _FakeComp(n)
                    setattr(self, n, c)
                    self.components[n] = c

            def unload_components(self, names: list[str] | str) -> None:
                for n in ([names] if isinstance(names, str) else list(names)):
                    setattr(self, n, None)
                    self.components.pop(n, None)

        pipe = _FakeModularPipe()
        out = run_modular_pipeline_staged(
            pipe,
            {"prompt": "ocean waves"},
            device="cpu",
            dtype=torch.float32,
            system={"offload_mode": "staged_unload", "precompute_and_unload_text_encoder": True},
            tuning={},
            output=["videos", "audio", "sampling_rate"],
        )
        self.assertEqual(out["videos"], [["frame0"]])
        self.assertEqual(out["sampling_rate"], 32000)
        # Strictly at most 1 heavy component resident at any point across all stages!
        self.assertEqual(max_concurrent_heavy[0], 1, f"events={events}")
        # After run finishes, all heavy components are unloaded cleanly.
        self.assertIsNone(pipe.text_encoder)
        self.assertIsNone(pipe.transformer)
        self.assertIsNone(pipe.vae)
        self.assertIsNone(pipe.audio_vae)

        # Verify `skip_blocks={"decode.video"}` (MiniMax-H3 audio-only extraction) skips loading video VAE.
        events.clear()
        out_aud = run_modular_pipeline_staged(
            pipe,
            {"prompt": "ocean waves"},
            device="cpu",
            dtype=torch.float32,
            system={"offload_mode": "staged_unload"},
            tuning={},
            output=["audio", "sampling_rate"],
            skip_blocks={"decode.video"},
        )
        self.assertEqual(out_aud["sampling_rate"], 32000)
        self.assertFalse(any("decode.video" in e for e in events), f"events={events}")


if __name__ == "__main__":
    unittest.main()
