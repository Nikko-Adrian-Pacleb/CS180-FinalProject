"""The look, built from course tools. Each piece is a separate switch in LookConfig
so it can be ablated on and off (docs/EVALUATION.md).

  grade_world      grade the world apart from the subject (we have the matte):
                   shoot in daylight for sharp mattes, grade to night afterwards
  rim_from_alpha   neon outline = band-pass (difference of Gaussians) of the matte
  shift_x          chromatic fringing = push R and B apart on purpose,
                   the inverse of Prokudin-Gorskii channel alignment (project 1)
  filters.bloom    glow = blurred copies of the afterimage layer added back in
"""
from __future__ import annotations

import numpy as np

from .color import luminance
from .filters import gaussian_blur


def grade_world(lin: np.ndarray, look, amount: float = 1.0) -> np.ndarray:
    """Darken, desaturate and tint the world. `amount` in [0, 1] fades the grade in."""
    if amount <= 0:
        return lin
    lum = luminance(lin)[..., None]
    graded = (lum + look.world_saturation * (lin - lum)) * (look.world_exposure * np.asarray(look.world_tint, np.float32))
    return lin + np.float32(amount) * (graded - lin)


def rim_from_alpha(alpha: np.ndarray, sigma: float) -> np.ndarray:
    """Outline intensity in [0, 1]: |G(sigma) - G(2.5 sigma)| applied to the matte.

    A band-pass filter responds only where the matte changes, i.e. at the
    silhouette, giving a soft line we can color and let bloom.
    """
    band = np.abs(gaussian_blur(alpha, sigma) - gaussian_blur(alpha, 2.5 * sigma))
    return np.clip(band * 4.0, 0.0, 1.0)


def shift_x(a: np.ndarray, d: int) -> np.ndarray:
    """Shift a 2-D array d pixels to the right (left if negative), zero-filled."""
    if d == 0:
        return a
    out = np.zeros_like(a)
    if d > 0:
        out[:, d:] = a[:, :-d]
    else:
        out[:, :d] = a[:, -d:]
    return out
