"""sRGB <-> linear light, luminance, and hue helpers.

Why linear light: glow is light, and light adds linearly. Adding two sRGB
values is not adding two lights, so bloom computed in sRGB looks muddy and
dim. `to_linear(..., linear=False)` exists only so the sRGB-vs-linear ablation
can run the identical pipeline with the conversion switched off.
"""
from __future__ import annotations

import numpy as np

LUMA = np.array([0.2126, 0.7152, 0.0722], np.float32)   # Rec. 709 weights (linear light)

_x = np.arange(256, dtype=np.float64) / 255.0
_DECODE = np.where(_x <= 0.04045, _x / 12.92, ((_x + 0.055) / 1.055) ** 2.4).astype(np.float32)
_PLAIN = _x.astype(np.float32)

_N = 4096
_y = np.linspace(0.0, 1.0, _N)
_ENCODE = np.round(np.where(_y <= 0.0031308, _y * 12.92, 1.055 * _y ** (1 / 2.4) - 0.055) * 255).astype(np.uint8)


def to_linear(img_u8: np.ndarray, linear: bool = True) -> np.ndarray:
    """uint8 sRGB -> float32 linear light in [0, 1] (lookup table, so it is fast)."""
    return (_DECODE if linear else _PLAIN)[img_u8]


def to_display(img: np.ndarray, linear: bool = True) -> np.ndarray:
    """float32 linear light -> uint8 sRGB, clipping to [0, 1]."""
    x = np.clip(img, 0.0, 1.0)
    if linear:
        return _ENCODE[(x * (_N - 1) + 0.5).astype(np.uint16)]
    return (x * 255.0 + 0.5).astype(np.uint8)


def luminance(rgb: np.ndarray) -> np.ndarray:
    """(H, W, 3) -> (H, W) relative luminance."""
    return rgb @ LUMA


def hue_to_rgb(h: float) -> np.ndarray:
    """Fully saturated RGB color for hue h in [0, 1) (HSV with s = v = 1)."""
    h = float(h) % 1.0
    i = int(h * 6.0)
    f = h * 6.0 - i
    q = 1.0 - f
    table = [(1, f, 0), (q, 1, 0), (0, 1, f), (0, q, 1), (f, 0, 1), (1, 0, q)]
    return np.array(table[i % 6], np.float32)


def hue_color(h: float, white: float = 0.12, equalize: float = 0.35) -> np.ndarray:
    """Neon tint color for an afterimage.

    A pure hue is mixed with a little white (neon reads as slightly pastel) and
    partly brightness-equalized, because pure blue is far darker than pure
    green at equal RGB magnitude and would otherwise make the trail pulse.
    """
    c = hue_to_rgb(h) * (1.0 - white) + white
    return (c / float(c @ LUMA) ** equalize).astype(np.float32)
