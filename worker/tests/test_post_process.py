"""Unit & synthetic end-to-end tests for ligma's Video Post-Processing pipeline."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class PostProcessUnitTests(unittest.TestCase):
    def test_target_dimensions_preserve_aspect_and_even_grid(self) -> None:
        from worker.postprocess.upscaler import compute_target_dimensions

        # Landscape 832x480 -> 1080p target height
        w, h = compute_target_dimensions(
            832, 480, {"enabled": True, "target_mode": "target_resolution", "target_height": 1080}
        )
        self.assertEqual(h, 1080)
        self.assertEqual(w % 2, 0)
        self.assertGreater(w, 1800)

        # Portrait 704x1280 -> 1080p sets short edge to 1080
        pw, ph = compute_target_dimensions(
            704, 1280, {"enabled": True, "target_mode": "target_resolution", "target_height": 1080}
        )
        self.assertEqual(pw, 1080)
        self.assertEqual(ph % 2, 0)
        self.assertGreater(ph, 1900)

        # Relative scale 1.5x
        sw, sh = compute_target_dimensions(
            832, 480, {"enabled": True, "target_mode": "scale_factor", "scale_factor": 1.5}
        )
        self.assertEqual((sw, sh), (1248, 720))

    def test_cosine_tiled_sr_has_zero_seam_error(self) -> None:
        from worker.postprocess.upscaler import run_tiled_sr_tensor

        # Smooth RGB gradient image 100x120 upscaled 2x via 64px tiles with 16px overlap
        yy, xx = np.mgrid[0:100, 0:120]
        img = np.stack(
            [
                (xx * 2 % 256).astype(np.uint8),
                (yy * 2 % 256).astype(np.uint8),
                ((xx + yy) % 256).astype(np.uint8),
            ],
            axis=-1,
        )

        def exact_2x(tile_u8: np.ndarray) -> np.ndarray:
            return np.repeat(np.repeat(tile_u8.astype(np.float32) / 255.0, 2, axis=0), 2, axis=1)

        untiled = exact_2x(img)
        tiled = run_tiled_sr_tensor(exact_2x, img, model_scale=2, tile_size=64, tile_overlap=16)
        self.assertEqual(tiled.shape, (200, 240, 3))
        max_diff = float(np.max(np.abs(tiled - untiled)))
        self.assertLess(max_diff, 1e-4)

    def test_rife_fps_and_timestep_schedule(self) -> None:
        from worker.postprocess.rife import (
            compute_interpolation_output_fps,
            plan_pair_timesteps,
        )

        # 24fps -> 60fps at 1.0x speed = 2.5x density
        out_fps, density = compute_interpolation_output_fps(
            24.0, {"rate_mode": "target_fps", "target_fps": 60, "speed_factor": 1.0}
        )
        self.assertAlmostEqual(out_fps, 60.0)
        self.assertAlmostEqual(density, 2.5)

        emitted = 0
        all_t = []
        for i in range(4):
            ts = plan_pair_timesteps(i, density, emitted)
            emitted += len(ts)
            all_t.extend(ts)
        # 4 source intervals * 2.5 = 10 evenly spaced output frames
        self.assertEqual(len(all_t), 10)

        # 0.5x slow-motion + 2x multiplier keeps native 24fps while doubling frames
        sl_fps, sl_density = compute_interpolation_output_fps(
            24.0, {"rate_mode": "multiplier", "multiplier": 2, "speed_factor": 0.5}
        )
        self.assertAlmostEqual(sl_fps, 24.0)
        self.assertAlmostEqual(sl_density, 2.0)

    def test_diffusion_vsr_temporal_chunks(self) -> None:
        from worker.postprocess.diffusion_vsr import plan_temporal_chunks, snap_chunk_4n_plus_1

        self.assertEqual(snap_chunk_4n_plus_1(20), 21)
        self.assertEqual(snap_chunk_4n_plus_1(21), 21)
        self.assertEqual(snap_chunk_4n_plus_1(3), 5)

        windows = plan_temporal_chunks(50, chunk_size=21, overlap=4)
        self.assertEqual(windows[0], (0, 21))
        self.assertEqual(windows[-1][1], 50)
        # Consecutive windows overlap by 4 frames
        self.assertEqual(windows[0][1] - windows[1][0], 4)

    def test_ffmpeg_filters_atempo_and_encoder_builders(self) -> None:
        from worker.postprocess.ffmpeg_filters import (
            build_atempo_chain,
            build_audio_mux_args,
            build_encoder_args,
            build_polish_filters,
            build_pre_cleanup_filters,
        )

        # 0.25x splits into two valid atempo=0.5 stages
        self.assertEqual(build_atempo_chain(0.25), ["atempo=0.5", "atempo=0.5000"])
        self.assertEqual(build_atempo_chain(1.0), [])

        pre = build_pre_cleanup_filters({"mode": "subtle_deflicker", "strength": 0.5})
        self.assertTrue(any("deflicker" in f for f in pre))

        pol = build_polish_filters(
            {
                "deband": "medium",
                "sharpen_mode": "cas",
                "sharpen_strength": 0.3,
                "color_preset": "cinematic_teal_orange",
                "film_grain": "fine_35mm",
                "film_grain_strength": 0.35,
            }
        )
        self.assertTrue(any("deband" in f for f in pol))
        self.assertTrue(any("cas=" in f for f in pol))
        self.assertTrue(any("noise=" in f for f in pol))
        # Film grain must be the very last Stage 4 filter
        self.assertTrue(pol[-1].startswith("noise="))

        h265_10 = build_encoder_args({"codec": "h265", "crf": 16, "bit_depth_10bit": True})
        self.assertIn("libx265", h265_10)
        self.assertIn("yuv420p10le", h265_10)
        self.assertIn("hvc1", h265_10)

        prores = build_encoder_args({"codec": "prores_422_hq"})
        self.assertIn("prores_ks", prores)
        self.assertIn("yuv422p10le", prores)

        aud_strip = build_audio_mux_args(
            {"audio_mode": "strip_audio"}, has_source_audio=True, speed_factor=1.0
        )
        self.assertEqual(aud_strip, ["-an"])

    def test_end_to_end_quick_ffmpeg_polish_on_synthetic_mp4(self) -> None:
        from worker.common import resolve_ffmpeg_bin
        from worker.postprocess.pipeline import _probe_dimensions_and_meta, run_post_process_pipeline

        try:
            ffmpeg_bin = resolve_ffmpeg_bin()
        except Exception:
            self.skipTest("ffmpeg not available")
        if not shutil.which(ffmpeg_bin) and not Path(ffmpeg_bin).is_file():
            self.skipTest("ffmpeg binary not found")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_mp4 = root / "assets" / "src.mp4"
            src_mp4.parent.mkdir(parents=True, exist_ok=True)
            out_mp4 = root / "outputs" / "polished.mp4"

            # Generate a tiny 0.5s 64x48 12fps video + sine audio track
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=0.5:size=64x48:rate=12",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=440:duration=0.5",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(src_mp4),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                self.skipTest(f"synthetic ffmpeg generation unsupported: {proc.stderr[:200]}")

            pp_cfg = {
                "preset": "quick_ffmpeg_polish",
                "temporal_cleanup": {"mode": "subtle_deflicker", "strength": 0.3, "stabilize": False},
                "upscale": {
                    "enabled": True,
                    "engine": "fsr_style_cas",
                    "target_mode": "scale_factor",
                    "scale_factor": 2.0,
                },
                "face_restore": {"engine": "off"},
                "interpolation": {"engine": "off", "speed_factor": 1.0},
                "polish": {
                    "deband": "subtle",
                    "sharpen_mode": "off",
                    "color_preset": "warm_film",
                    "film_grain": "fine_35mm",
                    "film_grain_strength": 0.25,
                },
                "encoding": {
                    "codec": "h264",
                    "quality": "high_quality",
                    "crf": 18,
                    "bit_depth_10bit": False,
                    "audio_mode": "keep_original",
                },
            }

            result = run_post_process_pipeline(
                project_root=root,
                input_video_path=src_mp4,
                out_path=out_mp4,
                pp_cfg=pp_cfg,
                system={},
                is_cancelled=lambda: False,
                on_progress=lambda *_a: None,
            )
            self.assertEqual(result, out_mp4)
            self.assertTrue(out_mp4.is_file())
            self.assertGreater(out_mp4.stat().st_size, 500)

            out_meta = _probe_dimensions_and_meta(out_mp4)
            self.assertEqual((out_meta["width"], out_meta["height"]), (128, 96))
            self.assertTrue(out_meta["has_audio"])


if __name__ == "__main__":
    unittest.main()
