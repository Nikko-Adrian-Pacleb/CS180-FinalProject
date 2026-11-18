"""Virtual camera: choose a new camera path after filming.

Once every frame is registered to the canvas, the real camera path is just the
sequence of homographies. We can replace it with any other path and re-render,
because the afterimages and the background both live on the canvas. Smoothing
the path is video stabilization (cf. Grundmann et al., CVPR 2011, who solve
for an L1-optimal path; we use a simple Gaussian low-pass).

Homography entries cannot be averaged directly (they are only defined up to
scale and mix rotation with perspective). Instead we smooth the trajectories of
the four frame corners on the canvas and refit a homography to them.
"""
from __future__ import annotations

import numpy as np

from ..filters import gaussian_kernel1d
from .homography import apply_h, fit_homography


def smooth_path(Hs: np.ndarray, w: int, h: int, sigma: float = 15.0) -> np.ndarray:
    """Low-pass the camera path. sigma is in frames. Returns (N, 3, 3) frame -> canvas."""
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    traj = np.stack([apply_h(H, corners) for H in Hs])                 # (N, 4, 2)
    k = gaussian_kernel1d(sigma).astype(np.float64)
    r = len(k) // 2
    padded = np.pad(traj, ((r, r), (0, 0), (0, 0)), mode="edge")
    smooth = sum(k[j] * padded[j:j + len(traj)] for j in range(len(k)))
    return np.stack([fit_homography(corners, c) for c in smooth])
