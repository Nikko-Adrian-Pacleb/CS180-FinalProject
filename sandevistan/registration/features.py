"""Feature detection and matching for registration.

Detection is OpenCV's SIFT (Lowe 2004), off the shelf. What is ours:
  * masking the person out before detection. A large moving subject otherwise
    contributes many consistent matches that RANSAC can lock onto, registering
    the frame to the person instead of the background. The matte we already
    have for the trail fixes that for free.
  * descriptor matching with Lowe's ratio test and a mutual-nearest check.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Features:
    pts: np.ndarray     # (N, 2) float64, full-resolution pixel coordinates
    desc: np.ndarray    # (N, 128) float32


def background_mask(alpha: np.ndarray | None, dilate_px: int = 12) -> np.ndarray | None:
    """uint8 mask, 255 where features are allowed: everything except the (dilated) person."""
    if alpha is None:
        return None
    person = (alpha > 0.1).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dilate_px + 1, 2 * dilate_px + 1))
    return ((1 - cv2.dilate(person, k)) * 255).astype(np.uint8)


def extract(gray_u8: np.ndarray, mask: np.ndarray | None = None, max_features: int = 3000, scale: float = 1.0) -> Features:
    """SIFT keypoints + descriptors, optionally detected at reduced `scale` for speed."""
    if scale != 1.0:
        gray_u8 = cv2.resize(gray_u8, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if mask is not None:
            mask = cv2.resize(mask, (gray_u8.shape[1], gray_u8.shape[0]), interpolation=cv2.INTER_NEAREST)
    kps, desc = cv2.SIFT_create(nfeatures=max_features).detectAndCompute(gray_u8, mask)
    if desc is None or len(kps) == 0:
        return Features(np.zeros((0, 2)), np.zeros((0, 128), np.float32))
    pts = np.array([k.pt for k in kps], np.float64) / scale
    return Features(pts, desc.astype(np.float32))


def match(fa: Features, fb: Features, ratio: float = 0.75):
    """Indices (ia, ib) of matches a -> b passing the ratio test and the mutual-nearest check."""
    if len(fa.pts) < 2 or len(fb.pts) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    a, b = fa.desc, fb.desc
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2.0 * (a @ b.T)     # squared L2, all pairs
    two = np.argpartition(d2, 1, axis=1)[:, :2]
    rows = np.arange(len(a))
    da, db = d2[rows, two[:, 0]], d2[rows, two[:, 1]]
    nearest = np.where(da <= db, two[:, 0], two[:, 1])
    best, second = np.minimum(da, db), np.maximum(da, db)
    good = best < (ratio ** 2) * second                    # ratio test on squared distances
    mutual = d2.argmin(axis=0)[nearest] == rows
    ia = np.flatnonzero(good & mutual)
    return ia, nearest[ia]
