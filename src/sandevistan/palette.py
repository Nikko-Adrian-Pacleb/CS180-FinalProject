"""Continuous color palettes for the afterimages.

Colors are a smooth function of a phase value, so consecutive afterimages
(including interpolated in-betweens) never jump in color.
"""

from __future__ import annotations

import colorsys

import numpy as np

# Neon stops inspired by the look of the effect, in RGB 0-255.
# The gradient is cyclic: the last stop blends back into the first.
_EDGERUNNERS_RGB = np.array(
    [
        (255, 40, 170),   # hot pink
        (255, 70, 60),    # red
        (255, 190, 40),   # amber
        (190, 255, 60),   # lime
        (40, 255, 170),   # mint
        (40, 200, 255),   # cyan
        (120, 90, 255),   # violet
    ],
    dtype=np.float32,
) / 255.0

_CYBER_RGB = np.array(
    [
        (255, 0, 200),
        (0, 240, 255),
        (255, 240, 0),
    ],
    dtype=np.float32,
) / 255.0

PALETTES = ("edgerunners", "rainbow", "cyber")


def _cyclic_gradient(stops: np.ndarray, phase: float) -> np.ndarray:
    n = len(stops)
    x = (phase % 1.0) * n
    i = int(np.floor(x)) % n
    f = x - np.floor(x)
    f = f * f * (3.0 - 2.0 * f)  # smoothstep between stops
    return stops[i] * (1.0 - f) + stops[(i + 1) % n] * f


def palette_color(name: str, phase: float) -> np.ndarray:
    """Return a BGR float32 color in [0, 1] for the given palette phase."""
    if name == "rainbow":
        rgb = np.array(colorsys.hsv_to_rgb(phase % 1.0, 0.85, 1.0), dtype=np.float32)
    elif name == "cyber":
        rgb = _cyclic_gradient(_CYBER_RGB, phase)
    elif name == "edgerunners":
        rgb = _cyclic_gradient(_EDGERUNNERS_RGB, phase)
    else:
        raise ValueError(f"unknown palette {name!r}; choose from {PALETTES}")
    return rgb[::-1].astype(np.float32).copy()
