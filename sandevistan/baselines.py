"""Baselines with no segmentation at all, to show what the matte buys us.

naive_echo: blend the last N raw frames. "mean" smears the whole image and
ghosts the background whenever anything changes; "max" keeps the brightest
pixel, so it only works for a bright subject on a dark background. Neither can
tint the copies or keep the live subject crisp on top.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class NaiveEcho:
    def __init__(self, n: int = 6, stride: int = 4, mode: str = "mean"):
        """Blend the current frame with n-1 earlier frames spaced `stride` frames apart."""
        self.n, self.stride, self.mode = n, stride, mode
        self.buf = deque(maxlen=(n - 1) * stride + 1)

    def __call__(self, frame_u8: np.ndarray) -> np.ndarray:
        self.buf.append(frame_u8)
        picks = list(self.buf)[::-1][::self.stride]          # newest first, every `stride`-th
        stack = np.stack(picks).astype(np.float32)
        if self.mode == "max":
            return stack.max(axis=0).astype(np.uint8)
        weights = np.linspace(1.0, 0.3, len(picks), dtype=np.float32)   # older copies fainter
        return np.tensordot(weights / weights.sum(), stack, axes=1).astype(np.uint8)
