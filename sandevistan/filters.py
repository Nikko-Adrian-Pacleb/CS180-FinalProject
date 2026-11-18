"""Filtering building blocks, written from the course material.

  * Gaussian kernel / blur            (project 2)
  * Gaussian + Laplacian pyramids     (project 2: multiresolution blending)
  * pyramid bloom                     (a fast stand-in for a Gaussian stack)
  * guided filter + guided upsampling (He et al., ECCV 2010: edge-aware matte cleanup)

OpenCV is used only for the raw convolution (`sepFilter2D`, `blur`); the
kernels and the algorithms on top of them are ours.
"""
from __future__ import annotations

import cv2
import numpy as np

_REFLECT = cv2.BORDER_REFLECT
_K5 = np.array([1, 4, 6, 4, 1], np.float32) / 16.0   # binomial approximation of a Gaussian


def gaussian_kernel1d(sigma: float, truncate: float = 3.0) -> np.ndarray:
    radius = max(1, int(truncate * sigma + 0.5))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-(x * x) / (2.0 * sigma * sigma))
    return (k / k.sum()).astype(np.float32)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Separable Gaussian blur; a no-op for sigma <= 0."""
    if sigma <= 0:
        return img
    k = gaussian_kernel1d(sigma)
    return cv2.sepFilter2D(img, -1, k, k, borderType=_REFLECT)


# ---------------------------------------------------------------- pyramids

def pyr_down(img: np.ndarray) -> np.ndarray:
    """Blur with the 5-tap binomial kernel, then drop every other row/column."""
    blurred = cv2.sepFilter2D(img, -1, _K5, _K5, borderType=_REFLECT)
    return np.ascontiguousarray(blurred[::2, ::2])


def pyr_up(img: np.ndarray, shape) -> np.ndarray:
    """Inverse of pyr_down: zero-stuff to `shape`, then blur (kernel x2 to keep brightness)."""
    h, w = shape[:2]
    up = np.zeros((h, w) + img.shape[2:], img.dtype)
    up[::2, ::2] = img
    return cv2.sepFilter2D(up, -1, _K5 * 2, _K5 * 2, borderType=_REFLECT)


def gaussian_pyramid(img: np.ndarray, levels: int) -> list:
    pyr = [img]
    for _ in range(levels):
        if min(pyr[-1].shape[:2]) < 4:
            break
        pyr.append(pyr_down(pyr[-1]))
    return pyr


def laplacian_pyramid(img: np.ndarray, levels: int) -> list:
    """Band-pass levels plus the low-pass residual as the last entry."""
    g = gaussian_pyramid(img, levels)
    return [g[i] - pyr_up(g[i + 1], g[i].shape) for i in range(len(g) - 1)] + [g[-1]]


def collapse(pyr: list) -> np.ndarray:
    out = pyr[-1]
    for band in reversed(pyr[:-1]):
        out = pyr_up(out, band.shape) + band
    return out


def laplacian_blend(a: np.ndarray, b: np.ndarray, mask: np.ndarray, levels: int = 4) -> np.ndarray:
    """Burt & Adelson multiresolution spline: `a` where mask = 1, `b` where mask = 0.

    Each frequency band is blended with a mask blurred to match that band, so
    low frequencies (lighting) mix over a wide region while edges stay sharp.
    """
    la, lb = laplacian_pyramid(a, levels), laplacian_pyramid(b, levels)
    gm = gaussian_pyramid(mask.astype(np.float32), levels)
    out = []
    for x, y, m in zip(la, lb, gm):
        m = m[..., None] if x.ndim == 3 else m
        out.append(m * x + (1.0 - m) * y)
    return collapse(out)


def bloom(emissive: np.ndarray, levels: int = 5) -> np.ndarray:
    """Glow: the sum of progressively blurrier copies of `emissive` (James & O'Rorke, GPU Gems).

    A true Gaussian stack blurs at full resolution with ever larger kernels.
    We blur by walking down a pyramid and back up instead, which gives the same
    wide soft halo at a small fraction of the cost. Output is the average of
    the levels, so `bloom_strength` means the same thing for any level count.
    """
    pyr = gaussian_pyramid(emissive, levels)
    if len(pyr) == 1:
        return emissive
    acc = pyr[-1]
    for lvl in range(len(pyr) - 2, 0, -1):
        acc = pyr_up(acc, pyr[lvl].shape) + pyr[lvl]
    return pyr_up(acc, pyr[0].shape) / float(len(pyr) - 1)


# ------------------------------------------------------------ guided filter

def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.blur(x, (2 * r + 1, 2 * r + 1), borderType=_REFLECT)


def _guided_coeffs(guide: np.ndarray, src: np.ndarray, r: int, eps: float):
    mean_i, mean_p = _box(guide, r), _box(src, r)
    var_i = _box(guide * guide, r) - mean_i * mean_i
    cov_ip = _box(guide * src, r) - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    return _box(a, r), _box(b, r)


def guided_filter(guide: np.ndarray, src: np.ndarray, radius: int, eps: float = 1e-3) -> np.ndarray:
    """Edge-aware smoothing of `src` (a matte) that follows edges in `guide` (gray image, [0, 1]).

    Locally models src = a * guide + b, so matte edges snap to image edges.
    """
    a, b = _guided_coeffs(guide.astype(np.float32), src.astype(np.float32), radius, eps)
    return a * guide + b


def guided_upsample(guide_full: np.ndarray, src_low: np.ndarray, radius: int = 4, eps: float = 1e-3) -> np.ndarray:
    """Upsample a low-resolution matte to the size of `guide_full`, edge-aware.

    Fits the linear model at low resolution, upsamples the *coefficients*
    (which are smooth), and applies them to the full-resolution guide. Use this
    on masks from fast low-resolution segmenters.
    """
    h, w = guide_full.shape[:2]
    lh, lw = src_low.shape[:2]
    guide_low = cv2.resize(guide_full, (lw, lh), interpolation=cv2.INTER_AREA)
    a, b = _guided_coeffs(guide_low.astype(np.float32), src_low.astype(np.float32), radius, eps)
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
    b = cv2.resize(b, (w, h), interpolation=cv2.INTER_LINEAR)
    return a * guide_full + b
