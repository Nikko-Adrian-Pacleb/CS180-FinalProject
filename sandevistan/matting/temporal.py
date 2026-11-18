"""Matte smoothing over time using optical flow.

Per-frame mattes flicker, and every flicker is copied into every afterimage,
where it shows up as shimmering ghost edges. We carry the previous (already
smoothed) matte forward along the optical flow and blend it with the current
one. The blend weight drops where the flow is unreliable (the warped previous
frame does not match the current frame), so fast limbs are not smeared.
"""
from __future__ import annotations

import cv2
import numpy as np


def dis_flow(preset=cv2.DISOPTICAL_FLOW_PRESET_MEDIUM):
    """OpenCV's Dense Inverse Search flow (Kroeger et al. 2016): fast on a CPU."""
    return cv2.DISOpticalFlow_create(preset)


def warp_by_flow(img: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Sample `img` at (x + flow_x, y + flow_y): pulls `img` into the frame the flow starts from."""
    h, w = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    return cv2.remap(img, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


class TemporalSmoother:
    def __init__(self, strength: float = 0.6, photo_sigma: float = 12.0):
        """strength: weight of the carried-forward matte where the flow is trusted (0 = off).
        photo_sigma: gray-level mismatch (0..255) at which trust has fallen to ~37%."""
        self.strength, self.photo_sigma = strength, photo_sigma
        self.flow = dis_flow()
        self.reset()

    def reset(self):
        self.prev_gray = self.prev_alpha = None

    def __call__(self, gray_u8: np.ndarray, alpha: np.ndarray) -> np.ndarray:
        out = alpha
        if self.prev_gray is not None and self.strength > 0:
            flow = self.flow.calc(gray_u8, self.prev_gray, None)        # current -> previous
            prev_alpha = warp_by_flow(self.prev_alpha, flow)
            prev_gray = warp_by_flow(self.prev_gray, flow)
            err = cv2.absdiff(gray_u8, prev_gray).astype(np.float32)
            trust = self.strength * np.exp(-(err / self.photo_sigma) ** 2)
            out = (1.0 - trust) * alpha + trust * prev_alpha
        self.prev_gray, self.prev_alpha = gray_u8, out
        return out.astype(np.float32)
