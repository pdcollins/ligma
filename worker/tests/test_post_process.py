"""Unit & synthetic end-to-end tests for ligma's Video Post-Processing pipeline."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover - optional in bare CI Python
    np = None  # type: ignore[assignment]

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
        if np is None:
            self.skipTest("numpy not installed in this Python interpreter")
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

        # Downsampling: 30fps -> 24fps at 1.0x speed = 0.8x density
        dn_fps, dn_density = compute_interpolation_output_fps(
            30.0, {"rate_mode": "target_fps", "target_fps": 24, "speed_factor": 1.0}
        )
        self.assertAlmostEqual(dn_fps, 24.0)
        self.assertAlmostEqual(dn_density, 0.8)

        # 2x speed-up keeping 24fps -> 0.5x density
        fast_fps, fast_density = compute_interpolation_output_fps(
            24.0, {"rate_mode": "target_fps", "target_fps": 24, "speed_factor": 2.0}
        )
        self.assertAlmostEqual(fast_fps, 24.0)
        self.assertAlmostEqual(fast_density, 0.5)

    def test_stream_rife_frames_upsample_downsample_cut_and_dedup(self) -> None:
        if np is None:
            self.skipTest("numpy not installed in this Python interpreter")
        from worker.postprocess.pipeline import _stream_rife_frames

        class StubRife:
            def __init__(self) -> None:
                self.calls: list[float] = []

            def interpolate(self, f0: np.ndarray, f1: np.ndarray, t: float) -> np.ndarray:
                self.calls.append(t)
                return np.clip(
                    np.round(f0.astype(np.float32) * (1.0 - t) + f1.astype(np.float32) * t),
                    0,
                    255,
                ).astype(np.uint8)

        # 10 distinct frames (pixel values 0, 20, 40, ..., 180)
        frames = [np.full((8, 8, 3), i * 20, dtype=np.uint8) for i in range(10)]

        # 2.0x upsampling: 9 intervals * 2 + 1 final = 19 frames
        stub = StubRife()
        out_2x = list(
            _stream_rife_frames(
                iter(frames),
                stub,  # type: ignore[arg-type]
                density_ratio=2.0,
                scene_cut_threshold=0.5,
                anime_dedup=False,
                is_cancelled=lambda: False,
            )
        )
        self.assertEqual(len(out_2x), 19)
        self.assertGreater(len(stub.calls), 0)

        # 0.5x downsampling: 10 frames -> 5 frames (no over-emission)
        stub_half = StubRife()
        out_half = list(
            _stream_rife_frames(
                iter(frames),
                stub_half,  # type: ignore[arg-type]
                density_ratio=0.5,
                scene_cut_threshold=0.5,
                anime_dedup=False,
                is_cancelled=lambda: False,
            )
        )
        self.assertEqual(len(out_half), 5)

        # 0.8x downsampling (30fps -> 24fps): 10 frames -> 8 frames
        stub_08 = StubRife()
        out_08 = list(
            _stream_rife_frames(
                iter(frames),
                stub_08,  # type: ignore[arg-type]
                density_ratio=0.8,
                scene_cut_threshold=0.5,
                anime_dedup=False,
                is_cancelled=lambda: False,
            )
        )
        self.assertEqual(len(out_08), 8)
        self.assertGreater(len(stub_08.calls), 0)

        # Scene-cut guard: huge jump (0 -> 255) skips interpolation
        cut_frames = [
            np.full((8, 8, 3), 0, dtype=np.uint8),
            np.full((8, 8, 3), 255, dtype=np.uint8),
        ]
        stub_cut = StubRife()
        out_cut = list(
            _stream_rife_frames(
                iter(cut_frames),
                stub_cut,  # type: ignore[arg-type]
                density_ratio=2.0,
                scene_cut_threshold=0.30,
                anime_dedup=False,
                is_cancelled=lambda: False,
            )
        )
        self.assertEqual(len(out_cut), 3)
        self.assertEqual(len(stub_cut.calls), 0)

        # Anime dedup ("on twos"): [A, A, B, B, C, C, D, D, E, E]
        dup_frames = [
            np.full((8, 8, 3), v, dtype=np.uint8)
            for v in (10, 10, 50, 50, 90, 90, 130, 130, 170, 170)
        ]
        stub_dedup_up = StubRife()
        out_dedup_up = list(
            _stream_rife_frames(
                iter(dup_frames),
                stub_dedup_up,  # type: ignore[arg-type]
                density_ratio=2.0,
                scene_cut_threshold=0.5,
                anime_dedup=True,
                is_cancelled=lambda: False,
            )
        )
        self.assertEqual(len(out_dedup_up), 20)
        self.assertGreater(len(stub_dedup_up.calls), 0)

        stub_dedup_dn = StubRife()
        out_dedup_dn = list(
            _stream_rife_frames(
                iter(dup_frames),
                stub_dedup_dn,  # type: ignore[arg-type]
                density_ratio=0.5,
                scene_cut_threshold=0.5,
                anime_dedup=True,
                is_cancelled=lambda: False,
            )
        )
        self.assertEqual(len(out_dedup_dn), 5)

    def test_ifnet_v4_padding_at_720p_and_1080p_uhd(self) -> None:
        if np is None:
            self.skipTest("numpy not installed in this Python interpreter")
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in this Python interpreter")

        from worker.postprocess.rife import RifeInterpolator, _build_rife_modules

        IFNetV4 = _build_rife_modules()
        # Lightweight 5-block IFNetV4 (same pyramid scales 16/8/4/2/1 as v4.25/v4.26)
        rife = object.__new__(RifeInterpolator)
        rife.device = "cpu"
        rife.dtype = torch.float32
        rife.ensemble = False
        rife.num_blocks = 5
        rife.model = IFNetV4(c_list=(16, 16, 16, 16, 16), encode_ch=4).eval()

        # 720p (standard scale, pad_div=64 -> 768x1280) & 1080p (UHD scale, pad_div=128 -> 1152x1920)
        for h, w in ((720, 1280), (1080, 1920)):
            scale_list, pad_div = rife._scale_list_and_pad_div(h, w)
            expected_div = 128 if max(h, w) >= 1080 else 64
            self.assertEqual(pad_div, expected_div)
            t0, oh, ow = rife._to_tensor(np.zeros((h, w, 3), dtype=np.uint8), pad_div)
            self.assertEqual((oh, ow), (h, w))
            self.assertEqual(t0.shape[2] % pad_div, 0)
            self.assertEqual(t0.shape[3] % pad_div, 0)
            with torch.inference_mode():
                out = rife.model(t0, t0, timestep=0.5, scale_list=scale_list)
            self.assertEqual(tuple(out[:, :, :h, :w].shape), (1, 3, h, w))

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

    def test_decoder_corrupt_file_raises_runtime_error(self) -> None:
        if np is None:
            self.skipTest("numpy not installed in this Python interpreter")
        from worker.common import resolve_ffmpeg_bin
        from worker.postprocess.pipeline import _iter_decoded_rgb_frames

        try:
            ffmpeg_bin = resolve_ffmpeg_bin()
        except Exception:
            self.skipTest("ffmpeg not available")
        if not shutil.which(ffmpeg_bin) and not Path(ffmpeg_bin).is_file():
            self.skipTest("ffmpeg binary not found")

        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "corrupt.mp4"
            bad.write_bytes(b"not a valid mp4 stream at all")
            with self.assertRaises(RuntimeError) as ctx:
                list(_iter_decoded_rgb_frames(ffmpeg_bin, bad, 64, 48, [], lambda: False))
            self.assertIn("FFmpeg video decode failed", str(ctx.exception))

    def test_run_cancellable_ffmpeg_terminates_on_cancel(self) -> None:
        from worker.common import CancelledError, resolve_ffmpeg_bin
        from worker.postprocess.pipeline import _run_cancellable_ffmpeg

        try:
            ffmpeg_bin = resolve_ffmpeg_bin()
        except Exception:
            self.skipTest("ffmpeg not available")
        if not shutil.which(ffmpeg_bin) and not Path(ffmpeg_bin).is_file():
            self.skipTest("ffmpeg binary not found")

        calls = 0

        def cancel_after_one() -> bool:
            nonlocal calls
            calls += 1
            return calls >= 2

        with tempfile.TemporaryDirectory() as tmp:
            out_file = Path(tmp) / "cancelled.mp4"
            cmd = [
                ffmpeg_bin,
                "-y",
                "-nostdin",
                "-hide_banner",
                "-nostats",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=60:size=320x240:rate=30",
                "-c:v",
                "libx264",
                str(out_file),
            ]
            with self.assertRaises(CancelledError):
                _run_cancellable_ffmpeg(cmd, cancel_after_one, lambda *_a: None, "cancel test")

    def test_encoder_early_exit_surfaces_ffmpeg_stderr(self) -> None:
        from unittest import mock

        from worker.common import resolve_ffmpeg_bin
        from worker.postprocess.pipeline import _StderrDrain

        try:
            ffmpeg_bin = resolve_ffmpeg_bin()
        except Exception:
            self.skipTest("ffmpeg not available")
        if not shutil.which(ffmpeg_bin) and not Path(ffmpeg_bin).is_file():
            self.skipTest("ffmpeg binary not found")

        # Directly verify _StderrDrain captures FFmpeg stderr cleanly without deadlocking
        proc = subprocess.Popen(
            [ffmpeg_bin, "-nostdin", "-hide_banner", "-v", "error", "-i", "/nonexistent_ligma_probe.mp4"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        drain = _StderrDrain(proc.stderr)
        proc.wait(timeout=10)
        msg = drain.finish()
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("nonexistent_ligma_probe", msg)

        # Also test neural-path BrokenPipeError conversion when encoder exits immediately
        if np is None:
            self.skipTest("numpy not installed; skipping neural BrokenPipeError check")
        try:
            import torch  # noqa: F401
        except ImportError:
            self.skipTest("torch not installed; skipping neural BrokenPipeError check")

        from worker.postprocess import pipeline as pp_mod

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_mp4 = root / "src.mp4"
            out_mp4 = root / "out.mp4"
            p = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-nostdin",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=0.4:size=64x48:rate=12",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(src_mp4),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            if p.returncode != 0:
                self.skipTest("synthetic ffmpeg generation unsupported")

            class _PassthroughUpscaler:
                def upscale_frame(self, frame: np.ndarray, w: int, h: int) -> np.ndarray:
                    return frame

            pp_cfg = {
                "preset": "custom",
                "temporal_cleanup": {"mode": "off", "strength": 0.0, "stabilize": False},
                "upscale": {
                    "enabled": True,
                    "engine": "span_clear_reality",
                    "target_mode": "scale_factor",
                    "scale_factor": 1.0,
                },
                "face_restore": {"engine": "off"},
                "interpolation": {"engine": "off", "speed_factor": 1.0},
                "polish": {"deband": "off", "sharpen_mode": "off", "color_preset": "none", "film_grain": "off"},
                "encoding": {"codec": "h264", "crf": 18, "audio_mode": "strip_audio"},
            }
            # Inject an invalid encoder filter so FFmpeg exits immediately with stderr
            with (
                mock.patch.object(pp_mod, "resolve_weight_file", return_value=Path("/tmp/fake.pth")),
                mock.patch.object(pp_mod, "load_spandrel_model", return_value=(object(), None)),
                mock.patch.object(pp_mod, "SpandrelUpscaler", return_value=_PassthroughUpscaler()),
                mock.patch.object(pp_mod, "build_polish_filters", return_value=["no_such_ffmpeg_filter_xyz"]),
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    pp_mod.run_post_process_pipeline(
                        project_root=root,
                        input_video_path=src_mp4,
                        out_path=out_mp4,
                        pp_cfg=pp_cfg,
                        system={"device": "cpu"},
                        is_cancelled=lambda: False,
                        on_progress=lambda *_a: None,
                    )
                self.assertIn("no_such_ffmpeg_filter_xyz", str(ctx.exception))

    def test_encoder_args_bt709_vp9_x265_audio_pcm_and_ext_validation(self) -> None:
        from worker.postprocess.ffmpeg_filters import (
            build_audio_mux_args,
            build_encoder_args,
            validate_codec_output_extension,
        )

        h265 = build_encoder_args({"codec": "h265", "crf": 22, "bit_depth_10bit": True})
        self.assertIn("-x265-params", h265)
        self.assertIn("log-level=error", h265)
        self.assertIn("-colorspace", h265)
        self.assertIn("bt709", h265)

        vp9 = build_encoder_args({"codec": "vp9", "crf": 36, "bit_depth_10bit": False})
        self.assertIn("-deadline", vp9)
        self.assertIn("good", vp9)
        self.assertIn("-cpu-used", vp9)
        self.assertIn("2", vp9)
        self.assertIn("36", vp9)  # not clamped down to 30!

        # PCM audio into MP4 must transcode to AAC, never `-c:a copy`
        pcm_mp4 = build_audio_mux_args(
            {"codec": "h264", "audio_mode": "keep_original"},
            has_source_audio=True,
            speed_factor=1.0,
            source_audio_codec="pcm_s16le",
        )
        self.assertIn("aac", pcm_mp4)
        self.assertNotIn("copy", pcm_mp4)

        aac_mp4 = build_audio_mux_args(
            {"codec": "h264", "audio_mode": "keep_original"},
            has_source_audio=True,
            speed_factor=1.0,
            source_audio_codec="aac",
        )
        self.assertIn("copy", aac_mp4)

        # Extension/codec validation
        validate_codec_output_extension({"codec": "h264"}, Path("clip.mp4"))
        validate_codec_output_extension({"codec": "prores_422_hq"}, Path("clip.mov"))
        validate_codec_output_extension({"codec": "vp9"}, Path("clip.webm"))
        with self.assertRaises(ValueError):
            validate_codec_output_extension({"codec": "prores_422_hq"}, Path("clip.mp4"))
        with self.assertRaises(ValueError):
            validate_codec_output_extension({"codec": "vp9"}, Path("clip.mp4"))

    def test_lut_escaping_with_spaces_and_apostrophe_live_ffmpeg(self) -> None:
        from worker.common import resolve_ffmpeg_bin
        from worker.postprocess.pipeline import run_post_process_pipeline

        try:
            ffmpeg_bin = resolve_ffmpeg_bin()
        except Exception:
            self.skipTest("ffmpeg not available")
        if not shutil.which(ffmpeg_bin) and not Path(ffmpeg_bin).is_file():
            self.skipTest("ffmpeg binary not found")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_mp4 = root / "assets" / "src.mp4"
            lut_file = root / "assets" / "o'brien luts" / "film's look.cube"
            out_mp4 = root / "outputs" / "graded.mp4"
            src_mp4.parent.mkdir(parents=True, exist_ok=True)
            lut_file.parent.mkdir(parents=True, exist_ok=True)
            # Minimal valid 2x2x2 identity 3D LUT
            lut_file.write_text(
                "LUT_3D_SIZE 2\n"
                "0.0 0.0 0.0\n"
                "1.0 0.0 0.0\n"
                "0.0 1.0 0.0\n"
                "1.0 1.0 0.0\n"
                "0.0 0.0 1.0\n"
                "1.0 0.0 1.0\n"
                "0.0 1.0 1.0\n"
                "1.0 1.0 1.0\n",
                encoding="utf-8",
            )
            p = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-nostdin",
                    "-f",
                    "lavfi",
                    "-i",
                    "testsrc=duration=0.3:size=64x48:rate=12",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    str(src_mp4),
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                check=False,
            )
            if p.returncode != 0:
                self.skipTest("synthetic ffmpeg generation unsupported")

            pp_cfg = {
                "preset": "custom",
                "temporal_cleanup": {"mode": "off", "strength": 0.0, "stabilize": False},
                "upscale": {"enabled": False},
                "face_restore": {"engine": "off"},
                "interpolation": {"engine": "off", "speed_factor": 1.0},
                "polish": {
                    "deband": "off",
                    "sharpen_mode": "off",
                    "color_preset": "none",
                    "lut_path": "assets/o'brien luts/film's look.cube",
                    "film_grain": "off",
                },
                "encoding": {"codec": "h264", "crf": 18, "audio_mode": "strip_audio"},
            }
            res = run_post_process_pipeline(
                project_root=root,
                input_video_path=src_mp4,
                out_path=out_mp4,
                pp_cfg=pp_cfg,
                system={},
                is_cancelled=lambda: False,
                on_progress=lambda *_a: None,
            )
            self.assertEqual(res, out_mp4)
            self.assertTrue(out_mp4.is_file())
            self.assertGreater(out_mp4.stat().st_size, 400)

    def test_rife_head_width_inference_and_missing_key_check(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in this Python interpreter")

        from worker.postprocess.rife import RifeInterpolator, _build_rife_modules, _infer_ifnet_shape

        IFNetV4 = _build_rife_modules()
        ref = IFNetV4(c_list=(32, 32, 32, 32), encode_ch=8, head_ch=32)
        sd = ref.state_dict()
        c_list, encode_ch, head_ch = _infer_ifnet_shape(sd)
        self.assertEqual(c_list, (32, 32, 32, 32))
        self.assertEqual(encode_ch, 8)
        self.assertEqual(head_ch, 32)

        with tempfile.TemporaryDirectory() as tmp:
            # Extra training-only `teacher.*` keys should be cleanly ignored
            good_sd = dict(sd)
            good_sd["teacher.dummy"] = torch.zeros(1)
            good_path = Path(tmp) / "rife_good.pkl"
            torch.save(good_sd, good_path)
            rife = RifeInterpolator(good_path, "cpu")
            self.assertEqual(rife.num_blocks, 4)

            # Missing inference keys must raise RuntimeError
            bad_sd = dict(sd)
            bad_sd.pop("block0.conv0.0.0.weight")
            bad_path = Path(tmp) / "rife_bad.pkl"
            torch.save(bad_sd, bad_path)
            with self.assertRaises(RuntimeError):
                RifeInterpolator(bad_path, "cpu")

    def test_diffusion_vsr_4n_plus_1_half_up_and_tail_padding(self) -> None:
        from worker.postprocess.diffusion_vsr import DiffusionVideoUpscaler, snap_chunk_4n_plus_1

        # Half-up rounding matching Rust: 7 -> 9, 11 -> 13, 19 -> 21
        self.assertEqual(snap_chunk_4n_plus_1(7), 9)
        self.assertEqual(snap_chunk_4n_plus_1(11), 13)
        self.assertEqual(snap_chunk_4n_plus_1(19), 21)

        if np is None:
            self.skipTest("numpy not installed in this Python interpreter")
        try:
            import PIL  # noqa: F401
        except ImportError:
            self.skipTest("Pillow not installed in this Python interpreter")

        seen_lengths: list[int] = []

        class _FakeResult:
            def __init__(self, frames: list[Any]) -> None:
                self.frames = [frames]

        class _FakePipe:
            def __call__(self, video: list[Any], num_inference_steps: int, height: int, width: int) -> Any:
                seen_lengths.append(len(video))
                return _FakeResult([im.resize((width, height)) for im in video])

        vsr = object.__new__(DiffusionVideoUpscaler)
        vsr.engine = "seed_vr2"
        vsr.repo_id = "test/fake"
        vsr.chunk_frames = 9
        vsr.num_steps = 1
        vsr.detail_blend = 1.0
        vsr.pipe = _FakePipe()

        # 6 frames is not 4n+1 -> padded to 9 for pipeline call, trimmed back to 6!
        frames = [np.full((16, 16, 3), i * 30, dtype=np.uint8) for i in range(6)]
        out = vsr.upscale_chunk(frames, 32, 32)
        self.assertEqual(seen_lengths, [9])
        self.assertEqual(len(out), 6)
        self.assertEqual(out[0].shape, (32, 32, 3))

        # Internal TypeError inside pipeline must NOT be swallowed
        class _BrokenPipe:
            def __call__(self, video: list[Any], num_inference_steps: int, height: int, width: int) -> Any:
                raise TypeError("internal tensor dtype mismatch")

        vsr.pipe = _BrokenPipe()
        with self.assertRaises(TypeError) as ctx:
            vsr.upscale_chunk(frames, 32, 32)
        self.assertIn("internal tensor dtype mismatch", str(ctx.exception))

    def test_stabilize_cancel_raises_and_single_warp(self) -> None:
        if np is None:
            self.skipTest("numpy not installed in this Python interpreter")
        try:
            import cv2  # noqa: F401
        except ImportError:
            self.skipTest("opencv not installed in this Python interpreter")

        from worker.common import CancelledError
        from worker.postprocess.stabilize import (
            apply_stabilization_frame,
            compute_stabilization_transforms,
        )

        frames = [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(5)]
        with self.assertRaises(CancelledError):
            compute_stabilization_transforms(frames, smoothing=0.5, is_cancelled=lambda: True)

        identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        warped = apply_stabilization_frame(frames[0], identity, zoom_scale=1.04)
        self.assertEqual(warped.shape, (32, 32, 3))

    def test_legacy_serde_keys_normalize_to_canonical_curated_keys(self) -> None:
        from worker.postprocess.ffmpeg_filters import (
            build_encoder_args,
            build_polish_filters,
            build_pre_cleanup_filters,
            validate_codec_output_extension,
        )
        from worker.postprocess.models import CURATED_WEIGHT_MIRRORS, normalize_post_process_key
        from worker.postprocess.pipeline import _needs_python_frame_pass

        for legacy, canonical in (
            ("ultra_sharp4x", "ultra_sharp_4x"),
            ("real_esrgan_x2_plus", "real_esrgan_x2plus"),
            ("real_esrgan_x4_plus", "real_esrgan_x4plus"),
            ("nomos8k_sc4x", "nomos_8k_sc_4x"),
            ("real_esrgan_anime6_b", "real_esrgan_anime_6b"),
            ("code_former", "codeformer"),
            ("rife425", "rife_425"),
            ("rife426", "rife_426"),
            ("rife422_lite", "rife_422_lite"),
        ):
            self.assertEqual(normalize_post_process_key(legacy), canonical)
            self.assertIn(canonical, CURATED_WEIGHT_MIRRORS)

        self.assertTrue(_needs_python_frame_pass({"interpolation": {"engine": "rife425"}}))
        self.assertTrue(_needs_python_frame_pass({"face_restore": {"engine": "code_former"}}))
        self.assertTrue(
            any("nlmeans=" in f for f in build_pre_cleanup_filters({"mode": "strong_denoise_nl_means", "strength": 0.5}))
        )
        heavy = build_polish_filters({"film_grain": "heavy16mm", "film_grain_strength": 0.5})
        self.assertTrue(any("allf=t" in f and "t+u" not in f for f in heavy))
        self.assertIn("prores_ks", build_encoder_args({"codec": "pro_res422_hq"}))
        validate_codec_output_extension({"codec": "pro_res422_hq"}, Path("clip.mov"))

    def test_spandrel_extra_arches_registers_codeformer_and_face_restorer_passes_weight(self) -> None:
        if np is None:
            self.skipTest("numpy not installed in this Python interpreter")
        try:
            import spandrel
            import torch
        except ImportError:
            self.skipTest("torch/spandrel not installed in this Python interpreter")

        from worker.postprocess.face_restore import FaceRestorer
        from worker.postprocess.models import load_spandrel_model

        # Loading an unrecognizable checkpoint must raise a descriptive RuntimeError (not empty UnsupportedModelError)
        # and must also have registered spandrel_extra_arches (CodeFormer) even without torch.jit.script.
        with tempfile.TemporaryDirectory() as tmp:
            bogus = Path(tmp) / "bogus.pth"
            torch.save({"unrelated.weight": torch.zeros(1)}, bogus)
            with self.assertRaises(RuntimeError) as ctx:
                load_spandrel_model(bogus, "cpu", half_precision=False)
            self.assertIn("bogus.pth", str(ctx.exception))

        arch_ids = {a.architecture.id for a in spandrel.MAIN_REGISTRY}
        self.assertIn("CodeFormer", arch_ids)

        # Verify FaceRestorer passes `weight=fidelity` (not `w=`) and normalizes [-1, 1] -> [0, 1].
        seen: dict[str, Any] = {}

        class _FakeCodeFormerModel:
            def __call__(self, x: Any, weight: float = 0.5) -> tuple[Any, Any]:
                seen["weight"] = weight
                seen["min"] = float(x.min())
                seen["max"] = float(x.max())
                return x, None

        class _FakeDesc:
            model = _FakeCodeFormerModel()

        fr = object.__new__(FaceRestorer)
        fr.model_desc = _FakeDesc()
        fr.device = "cpu"
        fr.dtype = torch.float32
        fr.engine = "codeformer"
        fr.fidelity = 0.72
        img = np.full((64, 64, 3), 128, dtype=np.uint8)
        img[0, 0] = [0, 0, 0]
        img[0, 1] = [255, 255, 255]
        out = fr._run_face_model(img)
        self.assertAlmostEqual(seen["weight"], 0.72, places=4)
        self.assertAlmostEqual(seen["min"], -1.0, places=3)
        self.assertAlmostEqual(seen["max"], 1.0, places=3)
        self.assertEqual(int(out[0, 0, 0]), 0)
        self.assertEqual(int(out[0, 1, 0]), 255)


if __name__ == "__main__":
    unittest.main()
