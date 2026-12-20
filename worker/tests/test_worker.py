"""Unit & IPC integration tests for the ligma Python worker (no GPU required)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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
            "video_concat",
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
        self.assertIn("volume=-3.00dB", joined)


if __name__ == "__main__":
    unittest.main()
