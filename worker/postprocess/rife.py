"""Self-contained pure-PyTorch Practical-RIFE v4.x frame interpolation engine.

Supports RIFE v4.22-lite, v4.25, and v4.26 state dicts without `cupy` or `basicsr`,
works cleanly across CUDA, ROCm, Apple Silicon MPS (FP32 grid_sample), and CPU,
and includes arbitrary timestep synthesis, UHD scale=0.5 auto-mode, scene-cut guarding,
anime duplicate-frame deduplication, and ensemble/TTA flow averaging.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np


def compute_frame_diff(frame_a: np.ndarray, frame_b: np.ndarray) -> float:
    """Fast normalized mean absolute pixel difference (`0.0..=1.0`) for scene-cut & anime dedup."""
    import numpy as np

    if frame_a.shape != frame_b.shape:
        return 1.0
    # Subsample stride-4 for negligible CPU overhead even on 4K frames
    a = frame_a[::4, ::4].astype(np.float32)
    b = frame_b[::4, ::4].astype(np.float32)
    return float(np.mean(np.abs(a - b)) / 255.0)


def compute_interpolation_output_fps(src_fps: float, interp_cfg: dict[str, Any]) -> tuple[float, float]:
    """Returns `(effective_output_fps, frame_density_ratio)` for an interpolation config.

    `frame_density_ratio` is the number of output frames per source frame interval before
    timestamp speed adjustments (e.g., `2.0` for 2× or 24fps->48fps; `2.5` for 24fps->60fps).
    """
    src = max(1.0, float(src_fps))
    speed = max(0.25, min(2.0, float(interp_cfg.get("speed_factor", 1.0))))
    rate_mode = str(interp_cfg.get("rate_mode", "target_fps")).lower()
    if rate_mode == "multiplier":
        mult = max(1, int(interp_cfg.get("multiplier", 2)))
        # With slow-mo (e.g. 0.5× + 2× mult), keep native playback fps so clip plays smoothly at 2× duration!
        out_fps = max(8.0, src * float(mult) * speed)
        density = float(mult)
        return out_fps, density

    target_fps = max(8.0, float(interp_cfg.get("target_fps", 48)))
    # Number of frames needed per source interval to achieve target_fps at playback speed.
    # May be < 1.0 when downsampling (e.g. 30fps -> 24fps or 2.0x playback speed).
    density = max(0.05, (target_fps / src) / speed)
    return target_fps, density


def plan_pair_timesteps(
    pair_idx: int,
    density_ratio: float,
    emitted_so_far: int,
) -> list[float]:
    """Computes exact fractional timesteps in `[0.0, 1.0)` to emit for source interval `[pair_idx, pair_idx+1]`.

    Guarantees uniform temporal spacing for both upsampling (`16->24fps`, `24->60fps`)
    and downsampling (`30->24fps`, `2x` speed).
    """
    if density_ratio <= 0.0:
        return []
    start_pos = pair_idx * density_ratio
    end_pos = (pair_idx + 1) * density_ratio
    # Emit every integer output frame index k with k >= emitted_so_far and k < end_pos
    k_start = max(emitted_so_far, int(math.ceil(start_pos - 1e-6)))
    k_end = int(math.ceil(end_pos - 1e-6))
    timesteps: list[float] = []
    for k in range(k_start, k_end):
        t = (k - start_pos) / density_ratio
        t = max(0.0, min(0.9999, t))
        timesteps.append(t)
    return timesteps


def _build_rife_modules() -> Any:
    """Lazily constructs Practical-RIFE v4.x (`IFNet`) PyTorch module classes."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def warp(ten_input: torch.Tensor, ten_flow: torch.Tensor) -> torch.Tensor:
        # Compute grid_sample in FP32 on MPS (and safely everywhere) to avoid Metal artifacts.
        orig_dtype = ten_input.dtype
        b, _, h, w = ten_flow.shape
        device = ten_input.device
        ten_h = (
            torch.linspace(-1.0, 1.0, w, device=device, dtype=torch.float32)
            .view(1, 1, 1, w)
            .expand(b, -1, h, -1)
        )
        ten_v = (
            torch.linspace(-1.0, 1.0, h, device=device, dtype=torch.float32)
            .view(1, 1, h, 1)
            .expand(b, -1, -1, w)
        )
        grid = torch.cat([ten_h, ten_v], 1)
        flow_f32 = ten_flow.float()
        norm_flow = torch.cat(
            [
                flow_f32[:, 0:1, :, :] / ((w - 1.0) / 2.0),
                flow_f32[:, 1:2, :, :] / ((h - 1.0) / 2.0),
            ],
            1,
        )
        g = (grid + norm_flow).permute(0, 2, 3, 1)
        pad_mode = "zeros" if device.type == "mps" else "border"
        warped = F.grid_sample(
            input=ten_input.float(),
            grid=g,
            mode="bilinear",
            padding_mode=pad_mode,
            align_corners=True,
        )
        return warped.to(orig_dtype)

    def conv(in_planes: int, out_planes: int, kernel_size: int = 3, stride: int = 1, padding: int = 1) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, bias=True),
            nn.LeakyReLU(0.2, True),
        )

    class Head(nn.Module):
        def __init__(self, head_ch: int = 16, out_ch: int = 4) -> None:
            super().__init__()
            self.cnn0 = nn.Conv2d(3, head_ch, 3, 2, 1)
            self.cnn1 = nn.Conv2d(head_ch, head_ch, 3, 1, 1)
            self.cnn2 = nn.Conv2d(head_ch, head_ch, 3, 1, 1)
            self.cnn3 = nn.ConvTranspose2d(head_ch, out_ch, 4, 2, 1)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x0 = self.relu(self.cnn0(x))
            x1 = self.relu(self.cnn1(x0))
            x2 = self.relu(self.cnn2(x1))
            return self.cnn3(x2)

    class ResConv(nn.Module):
        def __init__(self, c: int, dilation: int = 1) -> None:
            super().__init__()
            self.conv = nn.Conv2d(c, c, 3, 1, dilation, dilation=dilation, groups=1)
            self.beta = nn.Parameter(torch.ones((1, c, 1, 1)), requires_grad=True)
            self.relu = nn.LeakyReLU(0.2, True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.relu(self.conv(x) * self.beta + x)

    class IFBlock(nn.Module):
        def __init__(self, in_planes: int, c: int = 64) -> None:
            super().__init__()
            self.conv0 = nn.Sequential(
                conv(in_planes, c // 2, 3, 2, 1),
                conv(c // 2, c, 3, 2, 1),
            )
            self.convblock = nn.Sequential(
                ResConv(c),
                ResConv(c),
                ResConv(c),
                ResConv(c),
                ResConv(c),
                ResConv(c),
                ResConv(c),
                ResConv(c),
            )
            self.lastconv = nn.Sequential(
                nn.ConvTranspose2d(c, 4 * 13, 4, 2, 1),
                nn.PixelShuffle(2),
            )

        def forward(self, x: torch.Tensor, flow: torch.Tensor | None = None, scale: float = 1.0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            x = F.interpolate(x, scale_factor=1.0 / scale, mode="bilinear", align_corners=False)
            if flow is not None:
                flow = F.interpolate(flow, scale_factor=1.0 / scale, mode="bilinear", align_corners=False) * (1.0 / scale)
                x = torch.cat((x, flow), 1)
            feat = self.conv0(x)
            feat = self.convblock(feat)
            tmp = self.lastconv(feat)
            tmp = F.interpolate(tmp, scale_factor=scale, mode="bilinear", align_corners=False)
            flow_out = tmp[:, :4] * scale
            mask_out = tmp[:, 4:5]
            feat_out = tmp[:, 5:]
            return flow_out, mask_out, feat_out

    class IFNetV4(nn.Module):
        """Practical-RIFE v4.22 / v4.25 / v4.26 compatible IFNet (auto-sizes Head & IFBlock channels from state dict)."""

        def __init__(
            self,
            c_list: tuple[int, ...] = (192, 128, 96, 64, 32),
            encode_ch: int = 4,
            head_ch: int = 16,
        ) -> None:
            super().__init__()
            self.encode = Head(head_ch=head_ch, out_ch=encode_ch)
            in0 = 6 + 2 * encode_ch + 1
            in_rest = 6 + 2 * encode_ch + 1 + 5 + 8
            self.block0 = IFBlock(in0, c=c_list[0])
            self.block1 = IFBlock(in_rest, c=c_list[1])
            self.block2 = IFBlock(in_rest, c=c_list[2])
            self.block3 = IFBlock(in_rest, c=c_list[3])
            self.block4 = IFBlock(in_rest, c=c_list[4]) if len(c_list) >= 5 else None

        def forward(
            self,
            img0: torch.Tensor,
            img1: torch.Tensor,
            timestep: float = 0.5,
            scale_list: list[float] | None = None,
        ) -> torch.Tensor:
            blocks = [self.block0, self.block1, self.block2, self.block3]
            if self.block4 is not None:
                blocks.append(self.block4)
            if scale_list is None:
                scale_list = [16.0, 8.0, 4.0, 2.0, 1.0] if len(blocks) == 5 else [8.0, 4.0, 2.0, 1.0]

            f0 = self.encode(img0)
            f1 = self.encode(img1)
            t_map = (img0[:, :1].clone() * 0.0) + float(timestep)

            flow: torch.Tensor | None = None
            mask: torch.Tensor | None = None
            feat: torch.Tensor | None = None
            warped_img0 = img0
            warped_img1 = img1

            for idx, block in enumerate(blocks):
                sc = scale_list[idx]
                if flow is None:
                    flow, mask, feat = block(torch.cat((img0, img1, f0, f1, t_map), 1), None, scale=sc)
                else:
                    wf0 = warp(f0, flow[:, :2])
                    wf1 = warp(f1, flow[:, 2:4])
                    fd, md, feat = block(
                        torch.cat((warped_img0, warped_img1, wf0, wf1, t_map, mask, feat), 1),
                        flow,
                        scale=sc,
                    )
                    flow = flow + fd
                    mask = mask + md
                warped_img0 = warp(img0, flow[:, :2])
                warped_img1 = warp(img1, flow[:, 2:4])

            assert mask is not None
            blend = torch.sigmoid(mask)
            return warped_img0 * blend + warped_img1 * (1.0 - blend)

    return IFNetV4


def _infer_ifnet_shape(state_dict: dict[str, Any]) -> tuple[tuple[int, ...], int, int]:
    """Reads channel counts directly from a RIFE v4.x state dict so v4.22-lite, v4.25, and v4.26 all load cleanly."""
    head_ch = 16
    if "encode.cnn0.weight" in state_dict:
        head_ch = int(state_dict["encode.cnn0.weight"].shape[0])
    encode_ch = 4
    if "encode.cnn3.weight" in state_dict:
        encode_ch = int(state_dict["encode.cnn3.weight"].shape[1])
    channels: list[int] = []
    for idx in range(5):
        key = f"block{idx}.conv0.1.0.weight"
        if key in state_dict:
            channels.append(int(state_dict[key].shape[0]))
    if not channels:
        channels = [192, 128, 96, 64, 32]
    return tuple(channels), encode_ch, head_ch


_RIFE_TRAINING_ONLY_PREFIXES = ("teacher.", "caltime")


class RifeInterpolator:
    """Loaded RIFE v4.x interpolator with padding alignment, UHD scale, and optional ensemble."""

    def __init__(self, weight_path: Any, device: str, *, ensemble: bool = False) -> None:
        import torch

        self.device = device
        self.ensemble = bool(ensemble)
        raw_sd = torch.load(str(weight_path), map_location="cpu", weights_only=True)
        if isinstance(raw_sd, dict) and "state_dict" in raw_sd:
            raw_sd = raw_sd["state_dict"]
        cleaned_sd: dict[str, Any] = {}
        for k, v in raw_sd.items():
            key = k[7:] if k.startswith("module.") else k
            if any(key.startswith(pref) for pref in _RIFE_TRAINING_ONLY_PREFIXES):
                continue
            cleaned_sd[key] = v
        c_list, encode_ch, head_ch = _infer_ifnet_shape(cleaned_sd)
        IFNetV4 = _build_rife_modules()
        model = IFNetV4(c_list=c_list, encode_ch=encode_ch, head_ch=head_ch)
        missing, unexpected = model.load_state_dict(cleaned_sd, strict=False)
        if missing:
            raise RuntimeError(
                f"RIFE weight `{weight_path}` architecture mismatch: {len(missing)} missing inference keys "
                f"(first: {missing[:3]}; unexpected: {len(unexpected)})"
            )
        # Keep FP32 on MPS/CPU; FP16 on CUDA for speed
        self.dtype = torch.float16 if device.startswith("cuda") else torch.float32
        self.model = model.to(device=device, dtype=self.dtype).eval()
        self.num_blocks = len(c_list)

    def _scale_list_and_pad_div(self, h: int, w: int) -> tuple[list[float], int]:
        uhd = max(h, w) >= 1080
        base_scales = [16.0, 8.0, 4.0, 2.0, 1.0] if self.num_blocks >= 5 else [8.0, 4.0, 2.0, 1.0]
        scale_list = [s * (2.0 if uhd else 1.0) for s in base_scales]
        # Each IFBlock downsamples by `scale` then two stride-2 convs (4x total), so input
        # height & width must be divisible by `max(scale_list) * 4` (64 standard / 128 UHD for 5-block).
        pad_div = max(32, int(round(max(scale_list) * 4)))
        return scale_list, pad_div

    def _to_tensor(self, frame_rgb: np.ndarray, pad_div: int) -> tuple[Any, int, int]:
        import numpy as np
        import torch
        import torch.nn.functional as F

        h, w = frame_rgb.shape[:2]
        ten = (
            torch.from_numpy(np.ascontiguousarray(frame_rgb))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=self.device, dtype=self.dtype)
            / 255.0
        )
        ph = (pad_div - (h % pad_div)) % pad_div
        pw = (pad_div - (w % pad_div)) % pad_div
        if ph > 0 or pw > 0:
            ten = F.pad(ten, (0, pw, 0, ph), mode="replicate")
        return ten, h, w

    def interpolate(self, frame0_rgb: np.ndarray, frame1_rgb: np.ndarray, timestep: float) -> np.ndarray:
        import numpy as np
        import torch

        if timestep <= 1e-4:
            return frame0_rgb
        if timestep >= 1.0 - 1e-4:
            return frame1_rgb

        h, w = frame0_rgb.shape[:2]
        scale_list, pad_div = self._scale_list_and_pad_div(h, w)
        t0, h, w = self._to_tensor(frame0_rgb, pad_div)
        t1, _, _ = self._to_tensor(frame1_rgb, pad_div)

        with torch.inference_mode():
            mid = self.model(t0, t1, timestep=timestep, scale_list=scale_list)
            if self.ensemble:
                mid_rev = self.model(t1, t0, timestep=1.0 - timestep, scale_list=scale_list)
                mid = (mid + mid_rev) * 0.5
        mid = mid[:, :, :h, :w].squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).float().cpu().numpy()
        return np.clip(np.round(mid * 255.0), 0, 255).astype(np.uint8)

    def unload(self) -> None:
        """Releases model weights so GPU VRAM can be reclaimed immediately after interpolation."""
        self.model = None
