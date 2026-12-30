"""Unit tests for `worker.character` (identity metrics, yaw estimation, dHash, 2x2 split, CLI)."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

from worker.character.cli import _handle_request
from worker.character.identity import (
    compute_dhash,
    cosine_similarity,
    estimate_yaw_bucket,
    hamming_distance,
    score_candidates,
)
from worker.character.sheet_split import split_turnaround_2x2


class CharacterIdentityTests(unittest.TestCase):
    def test_cosine_similarity_bounds_and_exactness(self) -> None:
        try:
            import numpy as _np  # noqa: F401
        except ImportError:
            self.skipTest("numpy not installed")
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 1.0, places=5)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, places=5)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), 0.0, places=5)
        self.assertAlmostEqual(cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0, places=5)
        self.assertEqual(cosine_similarity([math.nan, 1.0], [1.0, 1.0]), 0.0)
        self.assertEqual(cosine_similarity([math.inf, 0.0], [1.0, 0.0]), 0.0)

    def test_yaw_bucket_estimation(self) -> None:
        # Centered nose between eyes -> front
        bucket, _ = estimate_yaw_bucket(100.0, 200.0, 150.0, bbox_x=60.0, bbox_w=180.0)
        self.assertEqual(bucket, "front")
        # Nose shifted toward left eye -> three_quarter_left
        bucket, _ = estimate_yaw_bucket(100.0, 200.0, 122.0, bbox_x=60.0, bbox_w=180.0)
        self.assertEqual(bucket, "three_quarter_left")
        # Nose shifted toward right eye -> three_quarter_right
        bucket, _ = estimate_yaw_bucket(100.0, 200.0, 178.0, bbox_x=60.0, bbox_w=180.0)
        self.assertEqual(bucket, "three_quarter_right")
        # Very narrow eye span relative to bbox -> profile
        bucket, _ = estimate_yaw_bucket(100.0, 110.0, 92.0, bbox_x=80.0, bbox_w=140.0)
        self.assertEqual(bucket, "profile_left")
        bucket, _ = estimate_yaw_bucket(180.0, 190.0, 205.0, bbox_x=80.0, bbox_w=140.0)
        self.assertEqual(bucket, "profile_right")
        # bbox_x == 0.0 edge case must not fall back to left_x
        bucket, _ = estimate_yaw_bucket(40.0, 50.0, 60.0, bbox_x=0.0, bbox_w=100.0)
        self.assertEqual(bucket, "profile_right")

    def test_dhash_identical_vs_distinct(self) -> None:
        try:
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow not installed")

        im1 = Image.new("RGB", (128, 128), (40, 40, 40))
        d1 = ImageDraw.Draw(im1)
        d1.rectangle([10, 10, 60, 118], fill=(220, 220, 220))
        im2 = im1.copy()

        im3 = Image.new("RGB", (128, 128), (20, 20, 20))
        d3 = ImageDraw.Draw(im3)
        d3.rectangle([64, 10, 118, 118], fill=(230, 230, 230))
        d3.polygon([(0, 0), (128, 128), (0, 128)], fill=(150, 150, 150))

        h1 = compute_dhash(im1)
        h2 = compute_dhash(im2)
        h3 = compute_dhash(im3)
        self.assertEqual(hamming_distance(h1, h2), 0)
        self.assertGreater(hamming_distance(h1, h3), 10)

    def test_split_turnaround_2x2_trims_dividers_and_aligns_16px(self) -> None:
        try:
            import numpy as _np  # noqa: F401
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow/numpy not installed")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sheet = root / "sheet.png"
            # Build a 512x512 2x2 grid with distinct quadrant colors + 4px black divider cross.
            im = Image.new("RGB", (512, 512), (180, 180, 180))
            draw = ImageDraw.Draw(im)
            draw.rectangle([0, 0, 255, 255], fill=(210, 120, 120))
            draw.rectangle([256, 0, 511, 255], fill=(120, 210, 120))
            draw.rectangle([0, 256, 255, 511], fill=(120, 120, 210))
            draw.rectangle([256, 256, 511, 511], fill=(210, 210, 120))
            # Black cross border
            draw.rectangle([254, 0, 257, 511], fill=(0, 0, 0))
            draw.rectangle([0, 254, 511, 257], fill=(0, 0, 0))
            im.save(sheet)

            out_dir = root / "outputs"
            # Verify traversal characters in stem_prefix are safely sanitized inside out_dir.
            panels = split_turnaround_2x2(sheet, out_dir, "../hero/s1")
            self.assertEqual(len(panels), 4)
            self.assertEqual(
                [p["shot_id"] for p in panels],
                ["s1-front", "s1-3q-left", "s1-profile", "s1-fullbody"],
            )
            for p in panels:
                out_p = Path(p["path"]).resolve()
                self.assertEqual(out_p.parent, out_dir.resolve())
                self.assertTrue(out_p.is_file())
                self.assertEqual(p["width"] % 16, 0)
                self.assertEqual(p["height"] % 16, 0)
                with Image.open(out_p) as pim:
                    # Ensure pure black border line was trimmed away from interior edges.
                    px_center = pim.getpixel((pim.width // 2, pim.height // 2))
                    self.assertNotEqual(px_center, (0, 0, 0))

    def test_cli_score_and_split_offline_graceful(self) -> None:
        try:
            import numpy as _np  # noqa: F401
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("Pillow/numpy not installed")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "outputs").mkdir()
            hero = root / "outputs" / "hero.png"
            c1 = root / "outputs" / "c1.png"
            c2 = root / "outputs" / "c2.png"

            im_a = Image.new("RGB", (256, 256), (100, 120, 140))
            ImageDraw.Draw(im_a).ellipse([40, 40, 200, 200], fill=(220, 180, 160))
            im_a.save(hero)
            im_a.save(c1)
            im_a.save(c2)  # Exact duplicate of c1

            resp = _handle_request(
                {
                    "op": "score",
                    "project_root": str(root),
                    "hero_paths": ["outputs/hero.png"],
                    "candidates": [
                        {"output_id": "out-1", "rel_path": "outputs/c1.png"},
                        {"output_id": "out-2", "rel_path": "outputs/c2.png"},
                    ],
                    "offline": True,
                }
            )
            # Even if OpenCV or ONNX models aren't installed in bare CI, CLI returns clean JSON.
            self.assertIn("ok", resp)
            if resp["ok"]:
                by_id = {r["output_id"]: r for r in resp["results"]}
                self.assertIsNone(by_id["out-1"]["duplicate_of"])
                self.assertEqual(by_id["out-2"]["duplicate_of"], "out-1")

            # Verify split_2x2 CLI path too
            split_resp = _handle_request(
                {
                    "op": "split_2x2",
                    "project_root": str(root),
                    "sheet_rel_path": "outputs/hero.png",
                    "out_dir_rel": "outputs",
                    "stem_prefix": "grid",
                }
            )
            self.assertTrue(split_resp["ok"])
            self.assertEqual(len(split_resp["panels"]), 4)
            # Ensure JSON serializable
            json.dumps(split_resp)

    def test_score_candidates_no_stage1_self_scoring_and_no_intragroup_dups(self) -> None:
        try:
            import cv2 as _cv2  # noqa: F401
            import numpy as np
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("cv2/numpy/Pillow not installed")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hero = root / "hero.png"
            s1_a = root / "s1_a.png"
            s1_b = root / "s1_b.png"
            s2_a = root / "s2_a.png"

            im = Image.new("RGB", (128, 128), (120, 130, 140))
            ImageDraw.Draw(im).rectangle([20, 20, 108, 108], fill=(200, 180, 160))
            for p in (hero, s1_a, s1_b, s2_a):
                im.save(p)

            # Distinct unit embeddings: hero=[1,0], anchor s1_a=[0.6,0.8], s1_b=[0.9,0.4359], s2_a=[0.6,0.8].
            # If s1_a were self-scored against itself in anchor_refs it would score 0.96 (> 0.90),
            # wrongly beating s1_b; with Stage 1 strictly scored against hero only, s1_a scores 0.60 < s1_b 0.90.
            # Meanwhile Stage 2 s2_a compares against both hero (0.60) and anchor s1_a (0.96) -> 0.96.
            emb_by_name = {
                "hero.png": np.array([1.0, 0.0], dtype=np.float32),
                "s1_a.png": np.array([0.6, 0.8], dtype=np.float32),
                "s1_b.png": np.array([0.9, math.sqrt(1.0 - 0.81)], dtype=np.float32),
                "s2_a.png": np.array([0.6, 0.8], dtype=np.float32),
            }

            class _FakeDetector:
                def setInputSize(self, _sz: Any) -> None:
                    pass

                def detect(self, bgr: Any) -> tuple[int, Any]:
                    # Encode marker byte into row so recognizer knows which file it came from.
                    marker = int(bgr[0, 0, 2])
                    return (
                        1,
                        np.array(
                            [[10, 10, 80, 80, 30, 35, 70, 35, 50, 50, 35, 70, 65, 70, marker]],
                            dtype=np.float32,
                        ),
                    )

            class _FakeRecognizer:
                def alignCrop(self, _bgr: Any, face_row: Any) -> int:
                    return int(face_row[14])

                def feature(self, marker: int) -> Any:
                    names = ["hero.png", "s1_a.png", "s1_b.png", "s2_a.png"]
                    return emb_by_name[names[marker]]

            def _fake_load_bgr(path: Path) -> tuple[Any, Any]:
                names = ["hero.png", "s1_a.png", "s1_b.png", "s2_a.png"]
                marker = names.index(path.name)
                bgr = np.zeros((128, 128, 3), dtype=np.uint8)
                bgr[0, 0, 2] = marker
                return im.copy(), bgr

            with (
                mock.patch(
                    "worker.character.identity._resolve_face_models",
                    return_value=(root / "y.onnx", root / "s.onnx", None, []),
                ),
                mock.patch("cv2.FaceDetectorYN.create", return_value=_FakeDetector()),
                mock.patch("cv2.FaceRecognizerSF.create", return_value=_FakeRecognizer()),
                mock.patch("worker.character.identity._load_bgr", side_effect=_fake_load_bgr),
            ):
                resp = score_candidates(
                    hero_paths=[hero],
                    anchor_refs=[{"output_id": "out-s1-a", "abs_path": str(s1_a)}],
                    candidates=[
                        {
                            "output_id": "out-s1-a",
                            "abs_path": str(s1_a),
                            "shot_id": "s1-front",
                            "stage": "stage1",
                            "selected": False,
                        },
                        {
                            "output_id": "out-s1-b",
                            "abs_path": str(s1_b),
                            "shot_id": "s1-front",
                            "stage": "stage1",
                            "selected": True,
                        },
                        {
                            "output_id": "out-s2-a",
                            "abs_path": str(s2_a),
                            "shot_id": "s2-01",
                            "stage": "stage2",
                            "selected": True,
                        },
                    ],
                    offline=True,
                )

            self.assertTrue(resp["ok"])
            by_id = {r["output_id"]: r for r in resp["results"]}
            # Stage 1 promoted anchor s1_a must NOT self-score 0.96; must score 0.60 against hero.
            self.assertAlmostEqual(by_id["out-s1-a"]["identity_score"], 0.6, places=3)
            self.assertAlmostEqual(by_id["out-s1-b"]["identity_score"], 0.9, places=3)
            # Stage 2 candidate DOES benefit from promoted anchor (0.96).
            self.assertAlmostEqual(by_id["out-s2-a"]["identity_score"], 0.96, places=3)
            # Intra-shot candidates (s1_a and s1_b share shot_id="s1-front") must NOT flag each other as duplicates.
            self.assertIsNone(by_id["out-s1-a"]["duplicate_of"])
            self.assertIsNone(by_id["out-s1-b"]["duplicate_of"])
            # Cross-shot identical image (s2_a vs selected s1_b) IS flagged as duplicate of selected shot.
            self.assertEqual(by_id["out-s2-a"]["duplicate_of"], "out-s1-b")

            # Incremental scoring with `dedup_peers`: only the new candidate is scored/returned,
            # while cross-shot duplicates against already-scored peers are still detected.
            with (
                mock.patch(
                    "worker.character.identity._resolve_face_models",
                    return_value=(root / "y.onnx", root / "s.onnx", None, []),
                ),
                mock.patch("cv2.FaceDetectorYN.create", return_value=_FakeDetector()),
                mock.patch("cv2.FaceRecognizerSF.create", return_value=_FakeRecognizer()),
                mock.patch("worker.character.identity._load_bgr", side_effect=_fake_load_bgr),
            ):
                inc = score_candidates(
                    hero_paths=[hero],
                    anchor_refs=[{"output_id": "out-s1-a", "abs_path": str(s1_a)}],
                    dedup_peers=[
                        {"output_id": "out-s1-b", "shot_id": "s1-front", "abs_path": str(s1_b)}
                    ],
                    candidates=[
                        {
                            "output_id": "out-s2-a",
                            "abs_path": str(s2_a),
                            "shot_id": "s2-01",
                            "stage": "stage2",
                            "selected": True,
                        }
                    ],
                    offline=True,
                )
            self.assertTrue(inc["ok"])
            self.assertEqual(len(inc["results"]), 1)
            self.assertEqual(inc["results"][0]["output_id"], "out-s2-a")
            self.assertEqual(inc["results"][0]["duplicate_of"], "out-s1-b")

    def test_arcface_fallback_and_ip_adapter_hook_and_extra_trainers(self) -> None:
        from worker.common import maybe_load_ip_adapter
        from worker.lora_train.dit_extra import dit_target_modules
        from worker.lora_train.flux1 import build_flux1_lora_metadata, flux1_target_modules_regex
        from worker.lora_train.sdxl import build_sdxl_lora_metadata, sdxl_target_modules

        # ArcFace offline graceful fallback
        resp = score_candidates([], [], offline=True, prefer_arcface=True)
        self.assertIn("ok", resp)

        # IP-Adapter helper sets active flag + scale + encoder kwargs cleanly for SDXL & FLUX.1
        class _FakeSdxlPipe:
            def __init__(self) -> None:
                self.loaded: tuple[Any, ...] | None = None
                self.scale: float | None = None

            def load_ip_adapter(
                self,
                repo: str,
                subfolder: str | None = None,
                weight_name: str | None = None,
                image_encoder_folder: str | None = None,
            ) -> None:
                self.loaded = (repo, subfolder, weight_name, image_encoder_folder)

            def set_ip_adapter_scale(self, scale: float) -> None:
                self.scale = scale

        class _FakeFluxPipe:
            dtype = "bf16"

            def __init__(self) -> None:
                self.loaded: tuple[Any, ...] | None = None
                self.scale: float | None = None

            def load_ip_adapter(
                self,
                repo: str,
                weight_name: str | None = None,
                image_encoder_pretrained_model_name_or_path: str | None = None,
                image_encoder_dtype: Any = None,
            ) -> None:
                self.loaded = (
                    repo,
                    weight_name,
                    image_encoder_pretrained_model_name_or_path,
                    image_encoder_dtype,
                )

            def set_ip_adapter_scale(self, scale: float) -> None:
                self.scale = scale

        pipe = _FakeSdxlPipe()
        self.assertFalse(
            maybe_load_ip_adapter(pipe, {}, default_repo="h94/IP-Adapter", default_weight_name="w.safetensors")
        )
        self.assertFalse(getattr(pipe, "_ligma_ip_adapter_active", False))

        self.assertTrue(
            maybe_load_ip_adapter(
                pipe,
                {"extra": {"ip_adapter_enabled": True, "ip_adapter_scale": 0.72}},
                default_repo="h94/IP-Adapter",
                default_subfolder="sdxl_models",
                default_weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors",
                default_image_encoder="models/image_encoder",
            )
        )
        self.assertTrue(getattr(pipe, "_ligma_ip_adapter_active", False))
        self.assertAlmostEqual(pipe.scale or 0.0, 0.72, places=3)
        self.assertEqual(
            pipe.loaded,
            ("h94/IP-Adapter", "sdxl_models", "ip-adapter-plus-face_sdxl_vit-h.safetensors", "models/image_encoder"),
        )

        # Custom repo must not inherit default subfolder/weight_name/image_encoder.
        self.assertTrue(
            maybe_load_ip_adapter(
                pipe,
                {"extra": {"ip_adapter_repo": "custom/ip-adapter"}},
                default_repo="h94/IP-Adapter",
                default_subfolder="sdxl_models",
                default_weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors",
                default_image_encoder="models/image_encoder",
            )
        )
        self.assertEqual(pipe.loaded, ("custom/ip-adapter", None, None, None))

        # FLUX.1 pipeline routes image_encoder via image_encoder_pretrained_model_name_or_path + dtype.
        flux_pipe = _FakeFluxPipe()
        self.assertTrue(
            maybe_load_ip_adapter(
                flux_pipe,
                {"extra": {"ip_adapter_enabled": True, "ip_adapter_scale": 0.6}},
                default_repo="XLabs-AI/flux-ip-adapter",
                default_weight_name="ip_adapter.safetensors",
                default_image_encoder="openai/clip-vit-large-patch14",
            )
        )
        self.assertEqual(
            flux_pipe.loaded,
            ("XLabs-AI/flux-ip-adapter", "ip_adapter.safetensors", "openai/clip-vit-large-patch14", "bf16"),
        )

        # Multi-architecture LoRA trainer metadata & target module helpers
        self.assertIn("proj_mlp", flux1_target_modules_regex("attention_and_mlp"))
        self.assertNotIn("proj_mlp", flux1_target_modules_regex("attention_only"))
        self.assertIn("ff.net.2", sdxl_target_modules("attention_and_mlp"))
        self.assertNotIn("ff.net.2", sdxl_target_modules("attention_only"))
        self.assertIn("w1", dit_target_modules("attention_and_mlp"))
        self.assertIn("txt_mlp.net.2", dit_target_modules("attention_and_mlp"))
        f1_meta = build_flux1_lora_metadata(
            model_id="black-forest-labs/FLUX.1-schnell",
            lora_cfg={"rank": 16, "alpha": 16, "trigger_word": "mira9k", "class_token": "woman"},
            steps_completed=500,
            final_loss=0.031,
        )
        self.assertEqual(f1_meta["modelspec.architecture"], "flux1-schnell")
        self.assertEqual(f1_meta["trigger_word"], "mira9k woman")
        self.assertIn("transformer.target_modules", json.loads(f1_meta["lora_adapter_metadata"]))
        sdxl_meta = build_sdxl_lora_metadata(
            model_id="stabilityai/stable-diffusion-xl-base-1.0",
            lora_cfg={"rank": 32, "alpha": 16, "trigger_word": "kairo7", "class_token": "man"},
            steps_completed=800,
            final_loss=0.025,
        )
        self.assertEqual(sdxl_meta["modelspec.architecture"], "sdxl")
        sdxl_adapter_meta = json.loads(sdxl_meta["lora_adapter_metadata"])
        self.assertIn("unet.lora_alpha", sdxl_adapter_meta)
        self.assertIn("unet.target_modules", sdxl_adapter_meta)

    def test_polish_small_faces_unpacks_spandrel_tuple_and_skips_unmodified(self) -> None:
        try:
            import numpy as _np  # noqa: F401
            import torch
            from PIL import Image
        except ImportError:
            self.skipTest("torch/numpy/Pillow not installed")

        from worker.character.face_polish import polish_small_faces

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "outputs").mkdir()
            img_p = root / "outputs" / "shot_01.png"
            img_unchanged = root / "outputs" / "shot_02.png"
            Image.new("RGB", (128, 128), (50, 60, 70)).save(img_p)
            Image.new("RGB", (128, 128), (80, 90, 100)).save(img_unchanged)

            class _FakeRestorer:
                def __init__(self, model_desc: Any, yunet_path: Path, **kwargs: Any) -> None:
                    self.model_desc = model_desc
                    self.kwargs = kwargs

                def restore_frame(self, rgb_arr: Any) -> Any:
                    if int(rgb_arr[0, 0, 0]) == 80:
                        return rgb_arr  # Unmodified -> must be skipped
                    out = rgb_arr.copy()
                    out[0, 0, 0] = 255
                    return out

            with (
                mock.patch("worker.postprocess.models.resolve_weight_file", return_value=root / "w.pth"),
                mock.patch(
                    "worker.postprocess.models.load_spandrel_model",
                    return_value=(object(), torch.float32),
                ) as mock_load,
                mock.patch("worker.postprocess.face_restore.FaceRestorer", _FakeRestorer),
            ):
                res = polish_small_faces(
                    root,
                    [
                        {"output_id": "o1", "abs_path": str(img_p), "face_px": 72},
                        {"output_id": "o2", "abs_path": str(img_unchanged), "face_px": 72},
                        {"output_id": "o3", "abs_path": str(img_p), "face_px": 18},  # < 24px skipped
                    ],
                    system={"device": "cpu"},
                )
            self.assertTrue(res["ok"])
            self.assertEqual(len(res["polished"]), 1)
            self.assertEqual(res["polished"][0]["output_id"], "o1")
            self.assertTrue((root / res["polished"][0]["new_rel_path"]).is_file())
            self.assertEqual(res["skipped"], 2)
            # Verify `half_precision=` was passed (not invalid `dtype=`).
            _, call_kwargs = mock_load.call_args
            self.assertIn("half_precision", call_kwargs)
            self.assertNotIn("dtype", call_kwargs)

    def test_cli_main_isolates_stdout_pollution(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            payload = json.dumps({"op": "unknown_op", "project_root": td})
            proc = subprocess.run(
                [sys.executable, "-m", "worker.character.cli"],
                input=payload,
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0)
            parsed = json.loads(proc.stdout.strip())
            self.assertFalse(parsed["ok"])


if __name__ == "__main__":
    unittest.main()
