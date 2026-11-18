"""Classic background subtraction: our own matting baseline.

Pipeline for one frame:
  1. Color distance to the clean plate in CIE Lab. Darkening (negative dL) is
     down-weighted, because a cast shadow darkens the floor without changing
     its color and we do not want shadows in the matte.
  2. Soft threshold (smoothstep between `lo` and `hi`) -> raw alpha.
  3. Morphological open/close on the solid core, then drop small connected
     components (noise, flicker far from the subject).
  4. Guided filter with the frame as guide, so matte edges follow image edges.

It fails where the subject matches the background color and under changing
light; that contrast with learned matting is the point of keeping it.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..filters import guided_filter


@dataclass
class BgSubConfig:
    lo: float = 9.0              # Lab distance where alpha starts rising
    hi: float = 24.0             # Lab distance where alpha reaches 1
    shadow_weight: float = 0.35  # weight of darkening in the distance (1 = no shadow suppression)
    pre_blur: float = 1.0        # Gaussian sigma applied before differencing (sensor noise), px at 1080p
    open_px: int = 3             # speckle removal radius, px at 1080p
    close_px: int = 9            # hole closing radius, px at 1080p
    min_component: float = 0.12  # keep components at least this fraction of the largest one
    min_area: float = 0.0004     # ...and at least this fraction of the frame
    refine: bool = True          # guided-filter edge refinement
    refine_radius: int = 6       # px at 1080p
    refine_eps: float = 2e-3


def median_plate(frames, max_samples: int = 25) -> np.ndarray:
    """Clean plate = per-pixel temporal median of (a subsample of) the frames.

    Works when every background pixel is uncovered in more than half of the
    samples, i.e. the subject keeps moving. Otherwise film a real clean plate
    (5 seconds of empty scene) and pass those frames instead.
    """
    frames = list(frames)
    step = max(1, len(frames) // max_samples)
    return np.median(np.stack(frames[::step][:max_samples]), axis=0).astype(np.uint8)


def to_lab(rgb_u8: np.ndarray, blur_sigma: float = 0.0) -> np.ndarray:
    """uint8 sRGB -> float32 CIE Lab (L in 0..100)."""
    x = rgb_u8.astype(np.float32) / 255.0
    if blur_sigma > 0:
        x = cv2.GaussianBlur(x, (0, 0), blur_sigma)
    return cv2.cvtColor(x, cv2.COLOR_RGB2Lab)


def _disk(radius: int) -> np.ndarray:
    r = max(1, int(round(radius)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def bgsub_alpha(frame_u8: np.ndarray, plate_lab: np.ndarray, cfg: BgSubConfig = BgSubConfig()) -> np.ndarray:
    """Matte for one frame given the plate already converted with `to_lab`."""
    h, w = frame_u8.shape[:2]
    s = h / 1080.0
    diff = to_lab(frame_u8, cfg.pre_blur * s) - plate_lab
    dl = diff[..., 0]
    dl = np.where(dl < 0, cfg.shadow_weight * dl, dl)
    dist = np.sqrt(dl * dl + diff[..., 1] ** 2 + diff[..., 2] ** 2)

    x = np.clip((dist - cfg.lo) / (cfg.hi - cfg.lo), 0.0, 1.0)
    alpha = x * x * (3.0 - 2.0 * x)                                    # smoothstep

    core = (alpha > 0.5).astype(np.uint8)
    core = cv2.morphologyEx(core, cv2.MORPH_OPEN, _disk(cfg.open_px * s))
    core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, _disk(cfg.close_px * s))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(core, connectivity=8)
    if n <= 1:
        return np.zeros((h, w), np.float32)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.flatnonzero((areas >= cfg.min_component * areas.max()) & (areas >= cfg.min_area * h * w)) + 1
    if len(keep) == 0:
        return np.zeros((h, w), np.float32)
    kept = np.isin(labels, keep).astype(np.uint8)

    gate = cv2.dilate(kept, _disk(cfg.close_px * s))                   # soft edges may extend a little past the core
    alpha = np.maximum(alpha * gate, kept.astype(np.float32))          # closed holes become solid
    if cfg.refine:
        gray = cv2.cvtColor(frame_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        alpha = guided_filter(gray, alpha, max(1, int(round(cfg.refine_radius * s))), cfg.refine_eps)
    return np.clip(alpha, 0.0, 1.0).astype(np.float32)


class BgSubMatter:
    """Callable matter around `bgsub_alpha` with a fixed plate (static camera)."""

    name = "bgsub"

    def __init__(self, plate_u8: np.ndarray, cfg: BgSubConfig = BgSubConfig()):
        self.cfg = cfg
        self.set_plate(plate_u8)

    def set_plate(self, plate_u8: np.ndarray):
        self.plate_lab = to_lab(plate_u8, self.cfg.pre_blur * plate_u8.shape[0] / 1080.0)

    def reset(self):
        pass

    def __call__(self, frame_u8: np.ndarray) -> np.ndarray:
        return bgsub_alpha(frame_u8, self.plate_lab, self.cfg)
