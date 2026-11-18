"""The world canvas: layout and background mosaic.

Canvas coordinates are the pixel coordinates of frame 0. The mosaic is an
image of the whole canvas; `T` (a translation) maps canvas -> mosaic pixels
so that nothing has negative coordinates.

The mosaic is a per-pixel temporal MEDIAN of the registered frames with the
person masked out, so it is a clean plate for the whole panorama. It is used
  * as the plate for background-subtraction matting under a panning camera,
  * to fill the area outside the current frame in the world / virtual-camera views.
"""
from __future__ import annotations

import cv2
import numpy as np

from .features import background_mask
from .homography import apply_h, translation


def canvas_layout(Hs: np.ndarray, w: int, h: int, max_dim: int = 6000):
    """Bounding box of all frames on the canvas. Returns (T, (canvas_w, canvas_h))."""
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float64)
    pts = np.concatenate([apply_h(H, corners) for H in Hs])
    pts = pts[np.isfinite(pts).all(axis=1)]
    x0, y0 = np.floor(pts.min(axis=0))
    x1, y1 = np.ceil(pts.max(axis=0))
    # A bad homography can send a corner to infinity; never let it blow up the canvas.
    x0, x1 = max(x0, w / 2 - max_dim / 2), min(x1, w / 2 + max_dim / 2)
    y0, y1 = max(y0, h / 2 - max_dim / 2), min(y1, h / 2 + max_dim / 2)
    return translation(-x0, -y0), (int(x1 - x0), int(y1 - y0))


def build_mosaic(get_frame, n: int, Hs: np.ndarray, T: np.ndarray, size, get_alpha=None,
                 max_samples: int = 24, budget_mb: int = 1200):
    """Median mosaic over a subsample of frames. Returns (mosaic RGB uint8, coverage bool mask).

    get_frame(i) -> RGB uint8; get_alpha(i) -> matte or None. Pixels under the
    (dilated) person are excluded so the person does not ghost into the plate.
    """
    cw, ch = size
    per_sample_mb = cw * ch * 3 * 2 / 1e6                      # uint16 stack
    samples = int(max(3, min(max_samples, n, budget_mb // max(per_sample_mb, 1e-6))))
    idx = np.unique(np.linspace(0, n - 1, samples).round().astype(int))

    SENTINEL = np.uint16(256)                                  # sorts after every real value
    stack = np.full((len(idx), ch, cw, 3), SENTINEL, np.uint16)
    count = np.zeros((ch, cw), np.int32)
    for s, i in enumerate(idx):
        frame = get_frame(int(i))
        M = T @ Hs[i]
        valid = np.full(frame.shape[:2], 255, np.uint8)
        if get_alpha is not None:
            valid = background_mask(get_alpha(int(i)), dilate_px=max(4, frame.shape[0] // 60))
        warped = cv2.warpPerspective(frame, M, (cw, ch), flags=cv2.INTER_LINEAR)
        ok = cv2.warpPerspective(valid, M, (cw, ch), flags=cv2.INTER_NEAREST) > 0
        stack[s][ok] = warped[ok]
        count += ok
    stack.sort(axis=0)                                         # invalid samples sink to the end
    pick = np.clip((count - 1) // 2, 0, len(idx) - 1)          # index of the median among the valid ones
    mosaic = np.take_along_axis(stack, pick[None, ..., None], axis=0)[0]
    mosaic[count == 0] = 0
    return mosaic.astype(np.uint8), count > 0


def plate_for_frame(mosaic: np.ndarray, T: np.ndarray, H: np.ndarray, size) -> np.ndarray:
    """The clean plate as seen from one frame: the mosaic warped back into frame coordinates."""
    return cv2.warpPerspective(mosaic, np.linalg.inv(T @ H), size, flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
