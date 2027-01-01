"""Unit tests for ligma's generalized `+LoRA` training backend (FLUX.2-klein + dataset utils)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from worker.adapters import get_adapter
from worker.common import read_safetensors_trigger_word, resolve_lora_source
from worker.lora_train import detect_trainer_family, get_trainer_module
from worker.lora_train.dataset import (
    choose_bucket,
    crop_and_resize_for_bucket,
    effective_sample_prompt,
    effective_trigger_phrase,
    resolve_sample_caption,
)
from worker.lora_train.flux2_klein import (
    build_lora_metadata,
    compute_lr_scale,
    detect_flux2_arch_tag,
    flux2_target_modules_regex,
    save_flux2_lora_atomic,
)


class LoraTrainDatasetTests(unittest.TestCase):
    def test_detect_trainer_family(self) -> None:
        self.assertEqual(detect_trainer_family("black-forest-labs/FLUX.2-klein-base-9B"), "flux2_klein")
        self.assertEqual(detect_trainer_family("black-forest-labs/FLUX.2-klein-base-4B"), "flux2_klein")
        self.assertEqual(detect_trainer_family("black-forest-labs/FLUX.2-klein-9b-kv"), "flux2_klein")
        self.assertEqual(detect_trainer_family("black-forest-labs/FLUX.1-dev"), "flux1")
        self.assertIsNone(detect_trainer_family("org/flux-2-dev"))
        self.assertEqual(detect_trainer_family("Tongyi-MAI/Z-Image"), "z_image")
        self.assertEqual(detect_trainer_family("Qwen/Qwen-Image"), "qwen_image")
        self.assertIsNone(detect_trainer_family("Qwen/Qwen-Image-2.1"))
        self.assertEqual(detect_trainer_family("stabilityai/stable-diffusion-xl-base-1.0"), "sdxl")
        self.assertEqual(detect_trainer_family("AstraliteHeart/pony-diffusion-v6-xl"), "sdxl")
        self.assertEqual(detect_trainer_family("stabilityai/sdxl-turbo"), "sdxl")
        self.assertEqual(detect_trainer_family("mock/flux2-klein"), "mock")
        self.assertIsNone(detect_trainer_family("some/flux2-klein-gguf"))
        self.assertIsNone(detect_trainer_family("Wan-AI/Wan2.2-TI2V-5B-Diffusers"))
        # Verify explicit 0 / 0.0 hyperparameters are never clobbered by truthiness defaults.
        from worker.lora_train.common import parse_training_hyperparams

        hp = parse_training_hyperparams(
            {"steps": 100, "warmup_steps": 0, "caption_dropout": 0.0, "max_grad_norm": 0.0}
        )
        self.assertEqual(hp["warmup_steps"], 0)
        self.assertEqual(hp["caption_dropout"], 0.0)
        self.assertEqual(hp["max_grad_norm"], 0.0)
        self.assertIsNotNone(get_trainer_module("black-forest-labs/FLUX.2-klein-base-9B"))
        self.assertIsNotNone(get_trainer_module("black-forest-labs/FLUX.1-dev"))
        self.assertIsNotNone(get_trainer_module("Tongyi-MAI/Z-Image"))
        self.assertIsNotNone(get_trainer_module("Qwen/Qwen-Image"))
        self.assertIsNotNone(get_trainer_module("stabilityai/stable-diffusion-xl-base-1.0"))
        with self.assertRaises(ValueError):
            get_trainer_module("Wan-AI/Wan2.2-TI2V-5B-Diffusers")

    def test_choose_bucket_alignment_and_aspect(self) -> None:
        # Portrait 2:3 -> tall bucket, both multiples of 16
        w, h = choose_bucket(800, 1200, 768, align=16, aspect_bucketing=True)
        self.assertEqual(w % 16, 0)
        self.assertEqual(h % 16, 0)
        self.assertLess(w, h)
        # Landscape 16:9 -> wide bucket
        w2, h2 = choose_bucket(1920, 1080, 768, align=16, aspect_bucketing=True)
        self.assertEqual(w2 % 16, 0)
        self.assertEqual(h2 % 16, 0)
        self.assertGreater(w2, h2)
        # Bucketing disabled -> square
        self.assertEqual(choose_bucket(1920, 1080, 768, align=16, aspect_bucketing=False), (768, 768))

    def test_caption_resolution_and_trigger_rules(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            img_p = Path(td) / "portrait_01.png"
            img_p.write_bytes(b"png")

            cfg_char = {"preset": "character", "trigger_word": "ohwx", "class_token": "woman"}
            self.assertEqual(effective_trigger_phrase(cfg_char), "ohwx woman")

            # Explicit input_description missing trigger -> prepends trigger phrase
            cap = resolve_sample_caption(img_p, 0, ["Reference 1: standing in a snowy street"], cfg_char)
            self.assertEqual(cap, "ohwx woman, standing in a snowy street")

            # Sibling .txt sidecar used when input_descriptions empty
            img_p.with_suffix(".txt").write_text("wearing a navy coat in a cafe", encoding="utf-8")
            cap2 = resolve_sample_caption(img_p, 0, [""], cfg_char)
            self.assertEqual(cap2, "ohwx woman, wearing a navy coat in a cafe")

            # Style preset appends `, in <trigger> <class>`
            cfg_style = {"preset": "style", "trigger_word": "wtrclr", "class_token": "style"}
            cap3 = resolve_sample_caption(img_p, 0, ["a mountain village at sunrise"], cfg_style)
            self.assertEqual(cap3, "a mountain village at sunrise, in wtrclr style")

            # Custom preset respects raw caption verbatim
            cfg_custom = {"preset": "custom", "trigger_word": "ohwx", "class_token": ""}
            cap4 = resolve_sample_caption(img_p, 0, ["raw exact manual caption"], cfg_custom)
            self.assertEqual(cap4, "raw exact manual caption")

            # Fallback sample prompt contains trigger phrase
            self.assertIn("ohwx woman", effective_sample_prompt(cfg_char))

    def test_lr_scheduler_curve(self) -> None:
        self.assertAlmostEqual(compute_lr_scale(0, 100, 10, "cosine"), 0.1, places=5)
        self.assertAlmostEqual(compute_lr_scale(9, 100, 10, "cosine"), 1.0, places=5)
        self.assertAlmostEqual(compute_lr_scale(99, 100, 10, "cosine"), 0.05, places=2)
        self.assertEqual(compute_lr_scale(50, 100, 10, "constant"), 1.0)
        self.assertEqual(compute_lr_scale(50, 100, 10, "constant_with_warmup"), 1.0)

    def test_mock_lora_train_and_project_relative_resolution(self) -> None:
        adapter = get_adapter("lora_train")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            item = {
                "id": "lora-1",
                "kind": "lora_train",
                "adapter": "lora_train",
                "model_id": "mock/flux2-klein",
                "output_path": "outputs/hero-char.safetensors",
                "tuning": {
                    "seed": 42,
                    "lora_train": {
                        "preset": "character",
                        "trigger_word": "ohwx",
                        "class_token": "woman",
                        "rank": 16,
                        "alpha": 16,
                        "steps": 3,
                    },
                },
            }
            events: list[tuple[int, int, str]] = []
            pipe = adapter.load_pipeline("mock/flux2-klein", {}, item["tuning"])
            out_path = adapter.run_item(
                pipe,
                root,
                item,
                [],
                {},
                lambda: False,
                lambda s, t, m: events.append((s, t, m)),
            )
            self.assertTrue(out_path.is_file())
            self.assertEqual(len(events), 3)
            self.assertEqual(read_safetensors_trigger_word(out_path), "ohwx woman")
            src, wn = resolve_lora_source("outputs/hero-char.safetensors", None, project_root=root)
            self.assertEqual(Path(src), out_path.parent)
            self.assertEqual(wn, "hero-char.safetensors")

    def test_crop_and_resize_exact_dimensions(self) -> None:
        try:
            from PIL import Image
        except ImportError:
            self.skipTest("Pillow not installed")
        img = Image.new("RGB", (1000, 600), color=(40, 80, 120))
        out = crop_and_resize_for_bucket(img, 512, 768, face_aware=True)
        self.assertEqual(out.size, (512, 768))

    def test_flux2_peft_mini_training_and_reload_roundtrip(self) -> None:
        try:
            import torch
            import torch.nn.functional as F
            from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel
            from peft import LoraConfig
            from safetensors import safe_open
        except ImportError:
            self.skipTest("torch/diffusers/peft/safetensors not installed")

        torch.manual_seed(0)
        transformer = Flux2Transformer2DModel(
            patch_size=1,
            in_channels=16,
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=16,
            num_attention_heads=2,
            joint_attention_dim=32,
            timestep_guidance_channels=32,
            axes_dims_rope=(4, 4, 4, 4),
            guidance_embeds=False,
        )
        transformer.requires_grad_(False)
        peft_cfg = LoraConfig(
            r=4,
            lora_alpha=8,
            init_lora_weights="gaussian",
            target_modules=flux2_target_modules_regex("attention_and_mlp"),
        )
        transformer.add_adapter(peft_cfg)
        trainable = [p for p in transformer.parameters() if p.requires_grad]
        self.assertGreater(len(trainable), 0)

        opt = torch.optim.AdamW(trainable, lr=1e-2)
        x0 = torch.randn(1, 4, 16)
        noise = torch.randn(1, 4, 16)
        sigma = torch.tensor([0.5])
        xt = (1.0 - sigma.view(1, 1, 1)) * x0 + sigma.view(1, 1, 1) * noise
        vel_target = noise - x0
        prompt_embeds = torch.randn(1, 6, 32)
        txt_ids = torch.zeros(1, 6, 4, dtype=torch.long)
        img_ids = torch.zeros(1, 4, 4, dtype=torch.long)

        losses = []
        for _ in range(5):
            opt.zero_grad()
            pred = transformer(
                hidden_states=xt,
                timestep=sigma,
                guidance=None,
                encoder_hidden_states=prompt_embeds,
                txt_ids=txt_ids,
                img_ids=img_ids,
                return_dict=False,
            )[0]
            loss = F.mse_loss(pred, vel_target)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))

        self.assertLess(losses[-1], losses[0], f"Expected training loss to decrease: {losses}")

        lora_cfg = {
            "preset": "character",
            "trigger_word": "ohwx",
            "class_token": "person",
            "rank": 4,
            "alpha": 8,
        }
        meta = build_lora_metadata(
            model_id="black-forest-labs/FLUX.2-klein-base-9B",
            lora_cfg=lora_cfg,
            steps_completed=5,
            final_loss=losses[-1],
            preview_rel="outputs/test_preview.png",
        )
        self.assertEqual(detect_flux2_arch_tag("black-forest-labs/FLUX.2-klein-base-4B"), "flux2-klein-4b")
        self.assertEqual(meta["modelspec.architecture"], "flux2-klein-9b")

        with tempfile.TemporaryDirectory() as td:
            out_file = Path(td) / "trained.safetensors"
            save_flux2_lora_atomic(transformer, out_file, meta)
            self.assertTrue(out_file.is_file())
            with safe_open(str(out_file), framework="pt") as f:
                hdr = f.metadata()
            self.assertEqual(hdr["trigger_word"], "ohwx person")
            self.assertEqual(hdr["ss_base_model_version"], "black-forest-labs/FLUX.2-klein-base-9B")
            parsed_adapter_meta = json.loads(hdr["lora_adapter_metadata"])
            self.assertEqual(parsed_adapter_meta["transformer.r"], 4)
            self.assertEqual(parsed_adapter_meta["transformer.lora_alpha"], 8)
            self.assertIn("transformer.target_modules", parsed_adapter_meta)

            # Reload into a brand-new Flux2Transformer2DModel via Flux2KleinPipeline.lora_state_dict
            # WITH return_lora_metadata=True + load_lora_into_transformer (matches real pipe.load_lora_weights)!
            fresh = Flux2Transformer2DModel(
                patch_size=1,
                in_channels=16,
                num_layers=1,
                num_single_layers=1,
                attention_head_dim=16,
                num_attention_heads=2,
                joint_attention_dim=32,
                timestep_guidance_channels=32,
                axes_dims_rope=(4, 4, 4, 4),
                guidance_embeds=False,
            )
            sd, lmeta = Flux2KleinPipeline.lora_state_dict(
                td, weight_name="trained.safetensors", return_lora_metadata=True
            )
            Flux2KleinPipeline.load_lora_into_transformer(
                sd,
                transformer=fresh,
                adapter_name="ligma_lora_0",
                metadata=lmeta,
            )
            self.assertIn("ligma_lora_0", fresh.peft_config)
            self.assertEqual(fresh.peft_config["ligma_lora_0"].r, 4)
            self.assertEqual(fresh.peft_config["ligma_lora_0"].lora_alpha, 8)

    def test_extra_lora_trainers_1step_smoke_and_atomic_save(self) -> None:
        """Runs 1-step PEFT LoRA smoke tests + atomic prefixed `.safetensors` saves for flux1, z_image, qwen_image, and sdxl."""
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
            from peft import LoraConfig
            from safetensors import safe_open
        except ImportError:
            self.skipTest("torch/peft/safetensors not installed")

        from worker.lora_train import sdxl as sdxl_tr
        from worker.lora_train.common import (
            build_prefixed_lora_metadata,
            collect_fp32_trainable_params,
            make_grad_scaler,
            save_prefixed_lora_atomic,
        )
        from worker.lora_train import flux1 as flux1_tr

        class _TinyBackbone(nn.Module):
            def __init__(self, target_names: list[str]) -> None:
                super().__init__()
                self.layers = nn.ModuleDict({n.replace(".", "_"): nn.Linear(8, 8) for n in target_names})

            def add_adapter(self, peft_cfg: LoraConfig) -> None:
                from peft import inject_adapter_in_model

                inject_adapter_in_model(peft_cfg, self)
                if not hasattr(self, "peft_config"):
                    self.peft_config = {}
                self.peft_config["default"] = peft_cfg

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                out = x
                for layer in self.layers.values():
                    out = layer(out)
                return out

        def _make_dit_meta(prefix: str, arch: str):
            return lambda **kw: build_prefixed_lora_metadata(prefix=prefix, arch_tag=arch, **kw)

        cases = [
            ("flux1", "transformer", "black-forest-labs/FLUX.1-dev", "flux1-dev", ["to_q", "to_k"], flux1_tr.build_flux1_lora_metadata),
            ("z_image", "transformer", "Tongyi-MAI/Z-Image", "z-image", ["to_q", "to_k"], _make_dit_meta("transformer", "z-image")),
            ("qwen_image", "transformer", "Qwen/Qwen-Image", "qwen-image", ["to_q", "to_k"], _make_dit_meta("transformer", "qwen-image")),
            ("sdxl", "unet", "stabilityai/stable-diffusion-xl-base-1.0", "sdxl", ["to_q", "to_k"], sdxl_tr.build_sdxl_lora_metadata),
        ]

        with tempfile.TemporaryDirectory() as td:
            for name, prefix, model_id, _arch, targets, meta_fn in cases:
                torch.manual_seed(0)
                backbone = _TinyBackbone(targets)
                backbone.requires_grad_(False)
                # Build Linear layers whose module names end in `to_q`/`to_k`
                backbone.to_q = nn.Linear(8, 8)
                backbone.to_k = nn.Linear(8, 8)
                backbone.to_q.requires_grad_(False)
                backbone.to_k.requires_grad_(False)
                peft_cfg = LoraConfig(r=4, lora_alpha=4, init_lora_weights="gaussian", target_modules=targets)
                backbone.add_adapter(peft_cfg)

                params = collect_fp32_trainable_params(torch, backbone, name)
                scaler = make_grad_scaler(torch, "cpu", torch.float32)
                opt = torch.optim.AdamW(params, lr=1e-2)

                x = torch.randn(1, 8)
                target = torch.randn(1, 8)
                opt.zero_grad()
                pred = backbone.to_k(backbone.to_q(x))
                loss = F.mse_loss(pred.float(), target)
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    scaler.step(opt)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()

                lora_cfg = {"preset": "character", "trigger_word": "ohwx", "class_token": "person", "rank": 4, "alpha": 4}
                meta = meta_fn(
                    model_id=model_id,
                    lora_cfg=lora_cfg,
                    steps_completed=1,
                    final_loss=float(loss.item()),
                    target_modules=targets,
                )
                out_file = Path(td) / f"{name}.safetensors"
                save_prefixed_lora_atomic(backbone, prefix, out_file, meta)
                self.assertTrue(out_file.is_file(), f"{name} did not write safetensors")
                with safe_open(str(out_file), framework="pt") as f:
                    hdr = f.metadata()
                    keys = list(f.keys())
                self.assertTrue(any(k.startswith(f"{prefix}.") for k in keys), f"{name} missing `{prefix}.` prefix")
                self.assertEqual(hdr["base_model"], model_id)
                self.assertEqual(hdr["trigger_word"], "ohwx person")
                self.assertIn(f"{prefix}.target_modules", json.loads(hdr["lora_adapter_metadata"]))

        # Verify `build_prefixed_lora_metadata` directly for consistency across engines
        m = build_prefixed_lora_metadata(
            prefix="unet",
            arch_tag="sdxl",
            model_id="stabilityai/stable-diffusion-xl-base-1.0",
            lora_cfg={"rank": 8, "alpha": 16, "trigger_word": "tok"},
            steps_completed=10,
            final_loss=0.12345,
            target_modules=["to_q"],
        )
        self.assertEqual(m["modelspec.architecture"], "sdxl")

    def test_sample_bucket_batch_weights_by_pool_size(self) -> None:
        import random
        from worker.lora_train.common import sample_bucket_batch

        rng = random.Random(12345)
        buckets = {
            (1024, 512): ["wide_only"],
            (768, 1024): [f"port_{i}" for i in range(8)],
        }
        keys = list(buckets.keys())
        wide_hits = 0
        port_hits = 0
        trials = 1800
        for _ in range(trials):
            batch = sample_bucket_batch(rng, buckets, keys, batch_size=2)
            self.assertEqual(len(batch), 2)
            if batch[0] == "wide_only":
                wide_hits += 1
            else:
                port_hits += 1
                # Sampling without replacement when batch_size <= len(pool)
                self.assertEqual(len(set(batch)), 2)
        # Expected ratio ~1:8 (~200 wide vs ~1600 portrait); verify strongly non-uniform (not 1:1)
        self.assertGreater(port_hits, wide_hits * 5)
        self.assertLess(wide_hits, trials // 4)

    def test_secondary_trigger_anti_bleed_caption_metadata_and_prompt_injection(self) -> None:
        from worker.core.prompts import active_lora_triggers
        from worker.lora_train.common import build_prefixed_lora_metadata

        with tempfile.TemporaryDirectory() as td:
            img_p = Path(td) / "shoe_ref.png"
            img_p.write_bytes(b"png")
            cfg = {
                "preset": "character",
                "trigger_word": "elena9k",
                "class_token": "woman",
                "secondary_triggers": ["zqv9k"],
            }
            # Standalone concept product photo carrying secondary trigger MUST NOT prepend `elena9k woman`
            prod_cap = resolve_sample_caption(
                img_p,
                0,
                ["zqv9k, studio product photograph of crimson sneakers, isolated on clean backdrop"],
                cfg,
            )
            self.assertFalse(prod_cap.startswith("elena9k"))
            self.assertIn("zqv9k", prod_cap)

            # Regular character caption without triggers still prepends `elena9k woman`
            char_cap = resolve_sample_caption(img_p, 0, ["standing in a rainy alley"], cfg)
            self.assertEqual(char_cap, "elena9k woman, standing in a rainy alley")

            # Metadata builder serializes `ligma.secondary_triggers`
            meta = build_prefixed_lora_metadata(
                prefix="transformer",
                arch_tag="flux2-klein-9b",
                model_id="black-forest-labs/FLUX.2-klein-base-9B",
                lora_cfg=cfg,
                steps_completed=1200,
                final_loss=0.031,
                target_modules=["to_q"],
            )
            self.assertEqual(json.loads(meta["ligma.secondary_triggers"]), ["zqv9k"])

            # Inference prompt trigger helper includes `active_secondary_triggers`
            triggers = active_lora_triggers(
                {
                    "loras": [
                        {
                            "repo_id": "outputs/elena.safetensors",
                            "trigger_word": "elena9k woman",
                            "auto_apply_trigger": True,
                            "secondary_triggers": ["zqv9k", "vxk7r"],
                            "active_secondary_triggers": ["zqv9k"],
                        }
                    ]
                }
            )
            self.assertEqual(triggers, ["elena9k woman", "zqv9k"])


if __name__ == "__main__":
    unittest.main()
