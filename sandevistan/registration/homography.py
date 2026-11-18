"""Homography estimation written from scratch: normalized DLT + RANSAC.

A homography is exact for a camera that only rotates (pan/tilt on a tripod),
whatever the scene depth. It is NOT exact when the camera translates
(parallax); that case is out of scope and listed as future work.
"""
from __future__ import annotations

import numpy as np


def apply_h(H: np.ndarray, pts) -> np.ndarray:
    """Apply a 3x3 homography to (N, 2) points (or a single (2,) point)."""
    pts = np.asarray(pts, np.float64)
    single = pts.ndim == 1
    p = np.atleast_2d(pts)
    q = np.c_[p, np.ones(len(p))] @ np.asarray(H, np.float64).T
    q = q[:, :2] / q[:, 2:3]
    return q[0] if single else q


def translation(tx: float, ty: float) -> np.ndarray:
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]])


def _normalize(pts: np.ndarray):
    """Hartley normalization: centroid to the origin, mean distance sqrt(2).
    Without it the DLT system is badly conditioned for pixel coordinates."""
    c = pts.mean(axis=0)
    d = np.sqrt(((pts - c) ** 2).sum(axis=1)).mean()
    s = np.sqrt(2.0) / max(d, 1e-12)
    T = np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])
    return T, (pts - c) * s


def _dlt_rows(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """The 2N x 9 direct-linear-transform system A h = 0 (supports a leading batch axis)."""
    x, y, u, v = src[..., 0], src[..., 1], dst[..., 0], dst[..., 1]
    z, o = np.zeros_like(x), np.ones_like(x)
    r1 = np.stack([-x, -y, -o, z, z, z, u * x, u * y, u], axis=-1)
    r2 = np.stack([z, z, z, -x, -y, -o, v * x, v * y, v], axis=-1)
    return np.concatenate([r1, r2], axis=-2)


def fit_homography(src, dst) -> np.ndarray:
    """Least-squares homography mapping src -> dst from N >= 4 correspondences."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    Ts, sn = _normalize(src)
    Td, dn = _normalize(dst)
    _, _, vt = np.linalg.svd(_dlt_rows(sn, dn))
    H = np.linalg.inv(Td) @ vt[-1].reshape(3, 3) @ Ts
    return H / H[2, 2]


def reprojection_error(H: np.ndarray, src, dst) -> np.ndarray:
    """Per-point distance |H(src) - dst| in pixels."""
    return np.sqrt(((apply_h(H, src) - np.asarray(dst, np.float64)) ** 2).sum(axis=1))


def ransac_homography(src, dst, thresh: float = 3.0, max_iters: int = 2000, confidence: float = 0.999,
                      seed: int = 0, batch: int = 256):
    """Robust homography src -> dst. Returns (H, inlier_mask), or (None, mask) on failure.

    Standard RANSAC: fit minimal 4-point samples, count points that reproject
    within `thresh` pixels, keep the best, stop early once enough samples have
    been drawn for the observed inlier ratio, then refit on all inliers.
    Hypotheses are solved and scored in batches (one batched SVD) for speed.
    """
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    n = len(src)
    none = (None, np.zeros(n, bool))
    if n < 4:
        return none
    Ts, sn = _normalize(src)
    Td, dn = _normalize(dst)
    thr2 = (thresh * Td[0, 0]) ** 2                       # threshold in normalized units
    sn_h = np.c_[sn, np.ones(n)]
    rng = np.random.default_rng(seed)

    best, best_count, needed, done = None, 0, max_iters, 0
    while done < needed:
        idx = rng.integers(0, n, size=(batch, 4))
        _, _, vt = np.linalg.svd(_dlt_rows(sn[idx], dn[idx]))
        Hb = vt[:, -1].reshape(batch, 3, 3)
        proj = np.einsum("bij,nj->bni", Hb, sn_h)
        with np.errstate(divide="ignore", invalid="ignore"):
            err2 = ((proj[..., :2] / proj[..., 2:3] - dn[None]) ** 2).sum(axis=-1)
        err2[~np.isfinite(err2)] = np.inf
        counts = (err2 < thr2).sum(axis=1)
        b = int(counts.argmax())
        if counts[b] > best_count:
            best_count, best = int(counts[b]), err2[b] < thr2
            ratio = best_count / n
            needed = min(max_iters, int(np.ceil(np.log(1.0 - confidence) / np.log(1.0 - ratio ** 4 + 1e-12))))
        done += batch
    if best is None or best_count < 4:
        return none

    inliers = best
    for _ in range(3):                                    # refit on inliers, re-select, repeat
        H = fit_homography(src[inliers], dst[inliers])
        new = reprojection_error(H, src, dst) < thresh
        if new.sum() < 4 or (new == inliers).all():
            break
        inliers = new
    return fit_homography(src[inliers], dst[inliers]), inliers


def corner_error(H_est: np.ndarray, H_gt: np.ndarray, w: int, h: int) -> float:
    """Mean distance (px) between the four frame corners mapped by two homographies."""
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    return float(np.sqrt(((apply_h(H_est, corners) - apply_h(H_gt, corners)) ** 2).sum(axis=1)).mean())
