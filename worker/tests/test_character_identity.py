"""Unit tests for `worker.character` (identity metrics, yaw estimation, dHash, 2x2 split, CLI)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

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
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0, 0.0], [1.0, 0.0, 0.0]), 1.0, places=5)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0, places=5)
        self.assertAlmostEqual(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), 0.0, places=5)
        self.assertAlmostEqual(cosine_similarity([0.0, 0.0], [1.0, 0.0]), 0.0, places=5)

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

    def test_dhash_identical_vs_distinct(self) -> None:
        from PIL import Image, ImageDraw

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
        from PIL import Image, ImageDraw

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
            panels = split_turnaround_2x2(sheet, out_dir, "hero_s1")
            self.assertEqual(len(panels), 4)
            self.assertEqual(
                [p["shot_id"] for p in panels],
                ["s1-front", "s1-3q-left", "s1-profile", "s1-fullbody"],
            )
            for p in panels:
                out_p = Path(p["path"])
                self.assertTrue(out_p.is_file())
                self.assertEqual(p["width"] % 16, 0)
                self.assertEqual(p["height"] % 16, 0)
                with Image.open(out_p) as pim:
                    # Ensure pure black border line was trimmed away from interior edges.
                    px_center = pim.getpixel((pim.width // 2, pim.height // 2))
                    self.assertNotEqual(px_center, (0, 0, 0))

    def test_cli_score_and_split_offline_graceful(self) -> None:
        from PIL import Image, ImageDraw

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

    def test_arcface_fallback_and_ip_adapter_hook_and_extra_trainers(self) -> None:
        from worker.common import maybe_load_ip_adapter
        from worker.lora_train.dit_extra import dit_target_modules
        from worker.lora_train.flux1 import build_flux1_lora_metadata, flux1_target_modules_regex
        from worker.lora_train.sdxl import build_sdxl_lora_metadata, sdxl_target_modules

        # ArcFace offline graceful fallback
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            resp = score_candidates([], [], offline=True, prefer_arcface=True)
            self.assertIn("ok", resp)

        # IP-Adapter helper sets active flag + scale cleanly on mock pipeline
        class _FakePipe:
            def __init__(self) -> None:
                self.loaded: tuple[Any, ...] | None = None
                self.scale: float | None = None

            def load_ip_adapter(self, repo: str, **kwargs: Any) -> None:
                self.loaded = (repo, kwargs)

            def set_ip_adapter_scale(self, scale: float) -> None:
                self.scale = scale

        pipe = _FakePipe()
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
            )
        )
        self.assertTrue(getattr(pipe, "_ligma_ip_adapter_active", False))
        self.assertAlmostEqual(pipe.scale or 0.0, 0.72, places=3)
        self.assertEqual(pipe.loaded[0], "h94/IP-Adapter")

        # Multi-architecture LoRA trainer metadata & target module helpers
        self.assertIn("proj_mlp", flux1_target_modules_regex("attention_and_mlp"))
        self.assertNotIn("proj_mlp", flux1_target_modules_regex("attention_only"))
        self.assertIn("ff.net.2", sdxl_target_modules("attention_and_mlp"))
        self.assertNotIn("ff.net.2", sdxl_target_modules("attention_only"))
        self.assertIn("w1", dit_target_modules("attention_and_mlp"))
        f1_meta = build_flux1_lora_metadata(
            model_id="black-forest-labs/FLUX.1-dev",
            lora_cfg={"rank": 16, "alpha": 16, "trigger_word": "mira9k", "class_token": "woman"},
            steps_completed=500,
            final_loss=0.031,
        )
        self.assertEqual(f1_meta["modelspec.architecture"], "flux1-dev")
        self.assertEqual(f1_meta["trigger_word"], "mira9k woman")
        sdxl_meta = build_sdxl_lora_metadata(
            model_id="stabilityai/stable-diffusion-xl-base-1.0",
            lora_cfg={"rank": 32, "alpha": 16, "trigger_word": "kairo7", "class_token": "man"},
            steps_completed=800,
            final_loss=0.025,
        )
        self.assertEqual(sdxl_meta["modelspec.architecture"], "sdxl")
        self.assertIn("unet.lora_alpha", sdxl_meta["lora_adapter_metadata"])


if __name__ == "__main__":
    unittest.main()
