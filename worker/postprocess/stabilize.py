"""Cross-platform OpenCV optical-flow video stabilization (zero FFmpeg libvidstab dependency)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:
    import numpy as np

from ..common import CancelledError


def compute_stabilization_transforms(
    frames_rgb: list[np.ndarray],
    smoothing: float = 0.5,
    is_cancelled: Callable[[], bool] | None = None,
) -> list[np.ndarray]:
    """Computes per-frame 2x3 affine stabilization matrices using LK optical flow + moving average."""
    import cv2
    import numpy as np

    n = len(frames_rgb)
    if n < 3:
        return [np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32) for _ in range(n)]

    transforms = np.zeros((n - 1, 3), dtype=np.float64)
    prev_gray = cv2.cvtColor(frames_rgb[0], cv2.COLOR_RGB2GRAY)

    for idx in range(1, n):
        if is_cancelled and is_cancelled():
            raise CancelledError("cancelled during camera stabilization")
        curr_gray = cv2.cvtColor(frames_rgb[idx], cv2.COLOR_RGB2GRAY)
        prev_pts = cv2.goodFeaturesToTrack(
            prev_gray, maxCorners=200, qualityLevel=0.01, minDistance=24, blockSize=3
        )
        if prev_pts is not None and len(prev_pts) >= 6:
            curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
            if curr_pts is not None and status is not None:
                valid = status.ravel() == 1
                p0 = prev_pts[valid]
                p1 = curr_pts[valid]
                if len(p0) >= 6:
                    m, _ = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC)
                    if m is not None:
                        dx = float(m[0, 2])
                        dy = float(m[1, 2])
                        da = float(np.arctan2(m[1, 0], m[0, 0]))
                        transforms[idx - 1] = [dx, dy, da]
        prev_gray = curr_gray

    trajectory = np.cumsum(transforms, axis=0)
    radius = max(3, min(n // 2, int(round(5 + max(0.0, min(1.0, smoothing)) * 25))))
    smoothed = np.copy(trajectory)
    for col in range(3):
        curve = trajectory[:, col]
        pad = np.pad(curve, (radius, radius), mode="edge")
        kernel = np.ones(2 * radius + 1, dtype=np.float64) / float(2 * radius + 1)
        smoothed[:, col] = np.convolve(pad, kernel, mode="valid")

    diff = smoothed - trajectory
    # Clamp max translation/rotation correction to prevent aggressive border loss
    h, w = frames_rgb[0].shape[:2]
    max_tx = w * 0.04
    max_ty = h * 0.04
    diff[:, 0] = np.clip(diff[:, 0], -max_tx, max_tx)
    diff[:, 1] = np.clip(diff[:, 1], -max_ty, max_ty)
    diff[:, 2] = np.clip(diff[:, 2], -0.04, 0.04)

    mats: list[np.ndarray] = [np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)]
    for idx in range(n - 1):
        dx, dy, da = diff[idx]
        c = float(np.cos(da))
        s = float(np.sin(da))
        mats.append(np.array([[c, -s, dx], [s, c, dy]], dtype=np.float32))
    return mats


def apply_stabilization_frame(
    frame_rgb: np.ndarray,
    affine_mat: np.ndarray,
    zoom_scale: float = 1.04,
) -> np.ndarray:
    """Applies stabilization + gentle center zoom in a single affine warp to avoid double-resampling blur."""
    import cv2
    import numpy as np

    h, w = frame_rgb.shape[:2]
    combined = affine_mat.astype(np.float64, copy=False)
    if zoom_scale > 1.001:
        z_mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), 0.0, zoom_scale)
        z_3 = np.vstack([z_mat, [0.0, 0.0, 1.0]])
        a_3 = np.vstack([combined, [0.0, 0.0, 1.0]])
        combined = (z_3 @ a_3)[:2, :]
    return cv2.warpAffine(
        frame_rgb,
        combined.astype(np.float32),
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
