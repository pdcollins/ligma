"""Unit & synthetic end-to-end tests for ligma's multi-clip video stitching, transitions,
AI seam trimming, duplicate bridge-frame detection, RIFE morphing, and multi-clip post-processing."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _make_synthetic_clip(
    ffmpeg_bin: str,
    dest: Path,
    *,
    color: str = "blue",
    duration: float = 0.6,
    size: str = "128x96",
    fps: int = 24,
    with_audio: bool = True,
    codec: str = "libx264",
    pix_fmt: str = "yuv420p",
) -> bool:
    cmd = [
        ffmpeg_bin,
        "-y",
        "-nostdin",
        "-hide_banner",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"color=c={color}:s={size}:r={fps}:d={duration}",
    ]
    if with_audio:
        cmd += [
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:sample_rate=48000:duration={duration}",
        ]
    cmd += ["-c:v", codec, "-pix_fmt", pix_fmt]
    if with_audio:
        cmd += ["-c:a", "aac", "-b:a", "128k"]
    cmd += ["-shortest", str(dest)]
    proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, check=False)
    return proc.returncode == 0 and dest.is_file()


class VideoConcatAndStitchTests(unittest.TestCase):
    def test_lossless_stream_copy_checks_codec_pix_fmt_dims_fps_audio_and_transitions(self) -> None:
        from worker.postprocess.stitch import can_lossless_stream_copy

        c1, c2 = Path("a.mp4"), Path("b.mp4")
        base_meta = {
            "width": 1280,
            "height": 720,
            "fps": 24.0,
            "video_codec": "h264",
            "pix_fmt": "yuv420p",
            "has_audio": True,
            "audio_codec": "aac",
            "audio_sample_rate": 48000,
            "audio_channels": 2,
        }
        # Matching streams + hard cut -> lossless stream copy allowed
        self.assertTrue(can_lossless_stream_copy([c1, c2], [base_meta, dict(base_meta)], {}, Path("out.mp4")))

        # Codec mismatch -> MUST NOT stream-copy
        hevc_meta = dict(base_meta, video_codec="hevc")
        self.assertFalse(can_lossless_stream_copy([c1, c2], [base_meta, hevc_meta], {}, Path("out.mp4")))

        # Pixel format mismatch (8-bit vs 10-bit) -> MUST NOT stream-copy
        tenbit_meta = dict(base_meta, pix_fmt="yuv420p10le")
        self.assertFalse(can_lossless_stream_copy([c1, c2], [base_meta, tenbit_meta], {}, Path("out.mp4")))

        # ProRes into .mp4 container -> incompatible container, MUST NOT stream-copy
        prores_meta = dict(base_meta, video_codec="prores", pix_fmt="yuv422p10le")
        self.assertFalse(can_lossless_stream_copy([c1, c2], [prores_meta, dict(prores_meta)], {}, Path("out.mp4")))
        self.assertTrue(can_lossless_stream_copy([c1, c2], [prores_meta, dict(prores_meta)], {}, Path("out.mov")))

        # Any transition, trim, dedup, target_fps, or audio_crossfade disables stream-copy
        self.assertFalse(
            can_lossless_stream_copy([c1, c2], [base_meta, dict(base_meta)], {"transition": "crossfade"}, Path("out.mp4"))
        )
        self.assertFalse(
            can_lossless_stream_copy([c1, c2], [base_meta, dict(base_meta)], {"trim_end_frames": 2}, Path("out.mp4"))
        )
        self.assertFalse(
            can_lossless_stream_copy([c1, c2], [base_meta, dict(base_meta)], {"drop_duplicate_bridge_frame": True}, Path("out.mp4"))
        )
        self.assertFalse(
            can_lossless_stream_copy([c1, c2], [base_meta, dict(base_meta)], {"target_fps": 60}, Path("out.mp4"))
        )
        self.assertFalse(
            can_lossless_stream_copy([c1, c2], [base_meta, dict(base_meta)], {"audio_crossfade_s": 0.1}, Path("out.mp4"))
        )

    def test_resolve_join_specs_applies_uniform_and_per_join_overrides(self) -> None:
        from worker.postprocess.stitch import resolve_join_specs

        specs = resolve_join_specs(
            4,
            {
                "transition": "fade",
                "transition_duration_s": 0.4,
                "morph_frames": 8,
                "join_overrides": [
                    {"join_index": 0, "transition": "rife_morph", "morph_frames": 10},
                    {"join_index": 2, "transition": "fadeblack", "duration_s": 0.75},
                    {"join_index": 99, "transition": "radial"},  # out of range -> ignored
                ],
            },
        )
        self.assertEqual(len(specs), 3)
        self.assertEqual(specs[0]["transition"], "rife_morph")
        self.assertEqual(specs[0]["morph_frames"], 10)
        self.assertEqual(specs[1]["transition"], "crossfade")
        self.assertAlmostEqual(specs[1]["duration_s"], 0.4)
        self.assertEqual(specs[2]["transition"], "dip_to_black")
        self.assertAlmostEqual(specs[2]["duration_s"], 0.75)

    def test_build_stitch_filtergraph_handles_mixed_hard_cut_and_xfade_with_acrossfade(self) -> None:
        from worker.postprocess.stitch import build_stitch_filtergraph

        metas = [
            {"duration_s": 2.0, "fps": 24.0, "frame_count": 48, "has_audio": True},
            {"duration_s": 2.0, "fps": 24.0, "frame_count": 48, "has_audio": False},
            {"duration_s": 2.0, "fps": 24.0, "frame_count": 48, "has_audio": True},
        ]
        joins = [
            {"transition": "dip_to_black", "duration_s": 0.5, "morph_frames": 6},
            {"transition": "hard_cut", "duration_s": 0.0, "morph_frames": 6},
        ]
        fc, v_out, a_out = build_stitch_filtergraph(
            metas,
            joins,
            target_w=1280,
            target_h=720,
            target_fps=24.0,
            include_audio=True,
            trim_start_frames=[0, 2, 0],
            trim_end_frames=[2, 0, 0],
            audio_crossfade_s=0.1,
            high_bit_depth=True,
        )
        self.assertIn("xfade=transition=fadeblack:duration=0.5000", fc)
        self.assertIn("acrossfade=d=0.5000", fc)
        self.assertIn("concat=n=2:v=1:a=0", fc)
        self.assertIn("anullsrc=", fc)
        self.assertIn("format=yuv420p10le", fc)
        self.assertIn("trim=start=", fc)
        self.assertIn("afade=t=in:", fc)
        self.assertEqual(v_out, "[vm1]")
        self.assertEqual(a_out, "[am1]")

    def test_stitch_module_imports_with_only_stdlib(self) -> None:
        code = (
            "import sys\n"
            "class _Block:\n"
            "    def find_spec(self, name, path=None, target=None):\n"
            "        if name.split('.')[0] in {'numpy', 'torch', 'diffusers', 'PIL', 'cv2', 'spandrel'}:\n"
            "            raise ModuleNotFoundError(f'blocked {name}')\n"
            "        return None\n"
            "sys.meta_path.insert(0, _Block())\n"
            "import worker.postprocess.stitch\n"
            "import worker.adapters.video_concat\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"stderr:\n{proc.stderr}")

    def test_end_to_end_lossless_copy_transitions_fps_dedup_and_multiclip_post_process(self) -> None:
        from worker.common import probe_video_metadata, resolve_ffmpeg_bin
        from worker.postprocess.pipeline import run_post_process_pipeline
        from worker.postprocess.stitch import detect_duplicate_bridge_frames, stitch_video_clips

        try:
            ffmpeg_bin = resolve_ffmpeg_bin()
        except Exception:
            self.skipTest("ffmpeg not available")
        if not shutil.which(ffmpeg_bin) and not Path(ffmpeg_bin).is_file():
            self.skipTest("ffmpeg binary not found")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            c1 = root / "c1.mp4"
            c2 = root / "c2.mp4"
            c3 = root / "c3.mp4"
            if not (
                _make_synthetic_clip(ffmpeg_bin, c1, color="blue", duration=0.8, fps=24, with_audio=True)
                and _make_synthetic_clip(ffmpeg_bin, c2, color="blue", duration=0.8, fps=24, with_audio=True)
                and _make_synthetic_clip(ffmpeg_bin, c3, color="red", duration=0.8, fps=24, with_audio=True)
            ):
                self.skipTest("synthetic ffmpeg clip creation unsupported")

            # 1. Duplicate bridge frame detection: c1 (blue) -> c2 (blue) matches, c2 (blue) -> c3 (red) does not!
            metas = [probe_video_metadata(c) for c in (c1, c2, c3)]
            extra = detect_duplicate_bridge_frames(ffmpeg_bin, [c1, c2, c3], metas, 0, 0)
            self.assertEqual(extra, [0, 1, 0])

            # 2. Lossless hard-cut stream copy
            out_copy = root / "out_copy.mp4"
            stitch_video_clips(
                [c1, c2],
                out_copy,
                {"transition": "hard_cut", "lossless_copy_when_matching": True},
                is_cancelled=lambda: False,
                on_progress=lambda *_a: None,
            )
            self.assertTrue(out_copy.is_file())
            self.assertGreater(out_copy.stat().st_size, 500)

            # 3. Mixed per-join transitions (dissolve + dip_to_black) + seam trims + target_fps=30
            out_xfade = root / "out_xfade.mp4"
            stitch_video_clips(
                [c1, c2, c3],
                out_xfade,
                {
                    "transition": "dissolve",
                    "transition_duration_s": 0.25,
                    "trim_start_frames": 1,
                    "trim_end_frames": 1,
                    "drop_duplicate_bridge_frame": True,
                    "target_fps": 30,
                    "join_overrides": [
                        {"join_index": 1, "transition": "dip_to_black", "duration_s": 0.25}
                    ],
                },
                is_cancelled=lambda: False,
                on_progress=lambda *_a: None,
            )
            self.assertTrue(out_xfade.is_file())
            xf_meta = probe_video_metadata(out_xfade)
            self.assertAlmostEqual(float(xf_meta["fps"]), 30.0, delta=1.5)
            self.assertTrue(xf_meta["has_audio"])

            # 4. RIFE Morph fallback to Crossfade when RIFE/torch is unavailable -> succeeds cleanly!
            out_fallback = root / "out_rife_fallback.mp4"
            with mock.patch("worker.postprocess.models.resolve_weight_file", side_effect=RuntimeError("no weights")):
                stitch_video_clips(
                    [c1, c3],
                    out_fallback,
                    {"transition": "rife_morph", "morph_frames": 6},
                    is_cancelled=lambda: False,
                    on_progress=lambda *_a: None,
                )
            self.assertTrue(out_fallback.is_file())
            self.assertGreater(out_fallback.stat().st_size, 500)

            # 5. Multi-clip direct VideoPostProcess (stitch first -> FFmpeg polish & encode in one pass)
            out_pp = root / "out_multiclip_pp.mp4"
            pp_cfg = {
                "preset": "quick_ffmpeg_polish",
                "temporal_cleanup": {"mode": "off", "strength": 0.0, "stabilize": False},
                "upscale": {"enabled": False},
                "face_restore": {"engine": "off"},
                "interpolation": {"engine": "off", "speed_factor": 1.0},
                "polish": {
                    "deband": "off",
                    "sharpen_mode": "cas",
                    "sharpen_strength": 0.3,
                    "color_preset": "none",
                    "film_grain": "off",
                },
                "encoding": {"codec": "h264", "crf": 20, "audio_mode": "keep_original"},
            }
            run_post_process_pipeline(
                project_root=root,
                input_video_path=c1,
                input_video_paths=[c1, c3],
                concat_cfg={"transition": "crossfade", "transition_duration_s": 0.2},
                out_path=out_pp,
                pp_cfg=pp_cfg,
                system={"device": "cpu"},
                is_cancelled=lambda: False,
                on_progress=lambda *_a: None,
            )
            self.assertTrue(out_pp.is_file())
            self.assertGreater(out_pp.stat().st_size, 500)

            # 6. RIFE Morph active synthesis path exercises real `RifeInterpolator.unload()` cleanly.
            try:
                import torch as _torch  # noqa: F401
            except ImportError:
                pass
            else:
                from worker.postprocess.rife import RifeInterpolator

                fake_rife = object.__new__(RifeInterpolator)
                fake_rife.model = object()
                fake_rife.interpolate = lambda a, b, t: (
                    (a.astype("float32") * (1.0 - t) + b.astype("float32") * t).astype("uint8")
                )
                out_rife = root / "out_rife_active.mp4"
                with (
                    mock.patch("worker.postprocess.models.resolve_weight_file", return_value=root / "fake.pkl"),
                    mock.patch("worker.postprocess.rife.RifeInterpolator", return_value=fake_rife),
                ):
                    stitch_video_clips(
                        [c1, c3],
                        out_rife,
                        {"transition": "rife_morph", "morph_frames": 4},
                        is_cancelled=lambda: False,
                        on_progress=lambda *_a: None,
                    )
                self.assertIsNone(fake_rife.model)
                self.assertTrue(out_rife.is_file())
                self.assertGreater(out_rife.stat().st_size, 500)


if __name__ == "__main__":
    unittest.main()
