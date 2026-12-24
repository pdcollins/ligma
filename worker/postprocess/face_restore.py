"""Zero-basicsr face restoration via OpenCV YuNet 5-point alignment + Spandrel CodeFormer / GFPGAN."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

# Standard FFHQ 512x512 5-point reference landmarks (left eye, right eye, nose, left mouth, right mouth)
_FFHQ_512_LANDMARKS_COORDS = (
    (192.98138, 239.94708),
    (318.90277, 240.19360),
    (256.63416, 314.01935),
    (201.26117, 371.41043),
    (313.08905, 371.15118),
)


def _feathered_ellipse_mask(size: int = 512) -> np.ndarray:
    """Soft elliptical alpha mask in `[0, 1]` eliminating hard square paste-back edges."""
    import cv2
    import numpy as np

    mask = np.zeros((size, size), dtype=np.float32)
    cv2.ellipse(
        mask,
        center=(size // 2, int(size * 0.52)),
        axes=(int(size * 0.40), int(size * 0.44)),
        angle=0.0,
        startAngle=0.0,
        endAngle=360.0,
        color=1.0,
        thickness=-1,
    )
    k = max(31, (size // 8) | 1)
    mask = cv2.GaussianBlur(mask, (k, k), 0)
    return np.clip(mask, 0.0, 1.0)


class FaceRestorer:
    """Detects faces with OpenCV YuNet, smooths 5-point landmarks temporally via EMA,
    runs Spandrel-loaded CodeFormer or GFPGAN v1.4, and blends seamlessly back into frames."""

    def __init__(
        self,
        model_desc: Any,
        yunet_onnx_path: Path,
        device: str,
        dtype: Any,
        *,
        engine: str = "codeformer",
        fidelity: float = 0.75,
        blend_strength: float = 0.80,
        temporal_smoothing: bool = True,
        min_face_px: int = 32,
    ) -> None:
        import cv2

        self.model_desc = model_desc
        self.device = device
        self.dtype = dtype
        self.engine = engine.lower()
        self.fidelity = max(0.0, min(1.0, float(fidelity)))
        self.blend_strength = max(0.0, min(1.0, float(blend_strength)))
        self.temporal_smoothing = bool(temporal_smoothing)
        self.min_face_px = max(12, int(min_face_px))
        self._detector = cv2.FaceDetectorYN.create(
            str(yunet_onnx_path),
            "",
            (320, 320),
            score_threshold=0.72,
            nms_threshold=0.35,
            top_k=16,
        )
        self._mask_512 = _feathered_ellipse_mask(512)
        self._prev_tracks: list[np.ndarray] = []

    def _smooth_landmarks(self, landmarks_list: list[np.ndarray]) -> list[np.ndarray]:
        import numpy as np

        if not self.temporal_smoothing or not landmarks_list:
            self._prev_tracks = [lm.copy() for lm in landmarks_list]
            return landmarks_list

        smoothed: list[np.ndarray] = []
        alpha = 0.65  # Responsive yet jitter-free EMA
        for lm in landmarks_list:
            center = lm.mean(axis=0)
            best_prev: np.ndarray | None = None
            best_dist = 1e9
            for prev in self._prev_tracks:
                d = float(np.linalg.norm(prev.mean(axis=0) - center))
                if d < best_dist:
                    best_dist = d
                    best_prev = prev
            face_span = max(20.0, float(np.linalg.norm(lm[1] - lm[0])) * 2.0)
            if best_prev is not None and best_dist < face_span:
                sm = alpha * lm + (1.0 - alpha) * best_prev
            else:
                sm = lm
            smoothed.append(sm.astype(np.float32))
        self._prev_tracks = [s.copy() for s in smoothed]
        return smoothed

    def _run_face_model(self, aligned_rgb: np.ndarray) -> np.ndarray:
        import numpy as np
        import torch

        # CodeFormer and GFPGANv1Clean operate on [-1, 1] normalized RGB tensors and return
        # `(image_tensor, ...)` in [-1, 1] (Spandrel's FaceSR `call_fn` does not remap range).
        ten = (
            torch.from_numpy(np.ascontiguousarray(aligned_rgb))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .to(device=self.device, dtype=self.dtype)
            / 255.0
        )
        ten_norm = ten * 2.0 - 1.0
        with torch.inference_mode():
            if self.engine == "codeformer":
                out = self.model_desc.model(ten_norm, weight=self.fidelity)
                if isinstance(out, tuple):
                    out = out[0]
                out = (out + 1.0) * 0.5
            elif self.engine == "gfpgan_v14":
                out = self.model_desc.model(ten_norm)
                if isinstance(out, tuple):
                    out = out[0]
                out = (out + 1.0) * 0.5
            else:
                out = self.model_desc(ten)
        arr = out.squeeze(0).clamp(0.0, 1.0).permute(1, 2, 0).float().cpu().numpy()
        return np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)

    def restore_frame(self, frame_rgb: np.ndarray) -> np.ndarray:
        import cv2
        import numpy as np

        h, w = frame_rgb.shape[:2]
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        self._detector.setInputSize((w, h))
        _, faces = self._detector.detect(bgr)
        if faces is None or len(faces) == 0:
            self._prev_tracks = []
            return frame_rgb

        raw_landmarks: list[np.ndarray] = []
        for det in faces:
            bw, bh = float(det[2]), float(det[3])
            if min(bw, bh) < self.min_face_px:
                continue
            # YuNet columns 4..13 are 5 (x, y) landmarks: right-eye, left-eye, nose, right-mouth, left-mouth
            pts = np.array(
                [
                    [det[4], det[5]],
                    [det[6], det[7]],
                    [det[8], det[9]],
                    [det[10], det[11]],
                    [det[12], det[13]],
                ],
                dtype=np.float32,
            )
            raw_landmarks.append(pts)

        if not raw_landmarks:
            self._prev_tracks = []
            return frame_rgb

        smoothed_landmarks = self._smooth_landmarks(raw_landmarks)
        canvas = frame_rgb.astype(np.float32)

        ffhq_512 = np.array(_FFHQ_512_LANDMARKS_COORDS, dtype=np.float32)
        for lm in smoothed_landmarks:
            m_mat, _ = cv2.estimateAffinePartial2D(lm, ffhq_512, method=cv2.LMEDS)
            if m_mat is None:
                continue
            aligned = cv2.warpAffine(
                frame_rgb,
                m_mat,
                (512, 512),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            restored = self._run_face_model(aligned)
            inv_m = cv2.invertAffineTransform(m_mat)
            warped_face = cv2.warpAffine(
                restored,
                inv_m,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_CONSTANT,
            ).astype(np.float32)
            warped_mask = cv2.warpAffine(
                self._mask_512,
                inv_m,
                (w, h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            alpha = (warped_mask * self.blend_strength)[:, :, None]
            canvas = warped_face * alpha + canvas * (1.0 - alpha)

        return np.clip(np.round(canvas), 0, 255).astype(np.uint8)
