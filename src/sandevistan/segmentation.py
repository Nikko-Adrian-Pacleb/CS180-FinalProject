"""Person extraction: MediaPipe segmentation plus temporal/edge refinement."""

from __future__ import annotations

import os
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np

_MODEL_BASE = "https://storage.googleapis.com/mediapipe-models/image_segmenter"
MODELS = {
    # Best full-body quality: 6 classes (background, hair, skin, clothes...).
    "multiclass": f"{_MODEL_BASE}/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
    # Fastest; tuned for people close to the camera.
    "selfie": f"{_MODEL_BASE}/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
    # Same as selfie, with a 16:9 input.
    "landscape": f"{_MODEL_BASE}/selfie_segmenter_landscape/float16/latest/selfie_segmenter_landscape.tflite",
}


class Segmenter(Protocol):
    def __call__(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        """Return a float32 HxW person probability in [0, 1]."""


def model_cache_dir() -> Path:
    base = os.environ.get("SANDEVISTAN_CACHE") or os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "sandevistan"
    )
    return Path(base)


def ensure_model(name: str) -> Path:
    """Return the local path of a segmentation model, downloading it once."""
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    url = MODELS[name]
    dest = model_cache_dir() / Path(url).name
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading segmentation model '{name}' to {dest} ...", file=sys.stderr)
    fd, tmp = tempfile.mkstemp(dir=dest.parent, suffix=".part")
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as resp:
            while chunk := resp.read(1 << 16):
                out.write(chunk)
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return dest


class MediaPipeSegmenter:
    """Wraps MediaPipe's ImageSegmenter in VIDEO mode (synchronous, so the mask
    always belongs to exactly the frame it is composited onto)."""

    def __init__(self, model: str = "multiclass", model_path: str | os.PathLike | None = None):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        path = Path(model_path) if model_path else ensure_model(model)
        options = vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=str(path)),
            running_mode=vision.RunningMode.VIDEO,
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self._seg = vision.ImageSegmenter.create_from_options(options)
        labels = [str(l).lower() for l in (self._seg.labels or [])]
        # Multi-class models put 'background' first: person = 1 - background.
        self._invert_first = len(labels) > 1 and "background" in labels[0]
        self._last_ts = -1

    def __call__(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        ts = max(int(timestamp_ms), self._last_ts + 1)  # MediaPipe needs strictly increasing timestamps
        self._last_ts = ts
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._seg.segment_for_video(image, ts)
        masks = result.confidence_masks
        conf = np.asarray(masks[0].numpy_view(), dtype=np.float32)
        if conf.ndim == 3:
            conf = conf[..., 0]
        person = 1.0 - conf if self._invert_first else conf
        h, w = frame_bgr.shape[:2]
        if person.shape != (h, w):
            person = cv2.resize(person, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(person, 0.0, 1.0)

    def close(self) -> None:
        self._seg.close()


def _smoothstep_arr(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class MaskRefiner:
    """Stabilizes the raw mask over time and snaps its edges to the image.

    * Temporal: blends with the previous mask (warped by camera motion) with a
      per-pixel weight that rises with disagreement. Static flicker is
      averaged out, but a moving limb is taken from the new frame immediately,
      so the mask never lags the person (no green "bites" when they move).
    * Spatial: a guided filter aligns the soft edge to real image edges, then
      a slight dilation covers the boundary so no green fringe touches them.
    """

    def __init__(self, dilate: int = 2, base_weight: float = 0.55, gain: float = 4.0):
        self.dilate = dilate
        self.base_weight = base_weight
        self.gain = gain
        self._prev: np.ndarray | None = None
        self._guided = hasattr(cv2, "ximgproc")

    def reset(self) -> None:
        self._prev = None

    def __call__(
        self,
        raw: np.ndarray,
        frame_bgr: np.ndarray,
        warp_prev: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> np.ndarray:
        m = raw.astype(np.float32, copy=False)
        if self._prev is not None and self._prev.shape == m.shape:
            prev = warp_prev(self._prev) if warp_prev else self._prev
            w = np.clip(self.base_weight + self.gain * np.abs(m - prev), 0.0, 1.0)
            m = prev + w * (m - prev)
        self._prev = m

        h, w_ = m.shape
        scale = 0.5 if w_ > 640 else 1.0
        if self._guided:
            if scale != 1.0:
                small_g = cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                small_m = cv2.resize(m, (small_g.shape[1], small_g.shape[0]), interpolation=cv2.INTER_AREA)
            else:
                small_g, small_m = frame_bgr, m
            guide = small_g.astype(np.float32) / 255.0
            refined = cv2.ximgproc.guidedFilter(guide, small_m, 4, 2e-3)
            if scale != 1.0:
                refined = cv2.resize(refined, (w_, h), interpolation=cv2.INTER_LINEAR)
        else:
            refined = cv2.GaussianBlur(m, (0, 0), 1.5)

        out = _smoothstep_arr(0.2, 0.7, refined)
        if self.dilate > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * self.dilate + 1, 2 * self.dilate + 1))
            out = cv2.dilate(out, k)
        return out.astype(np.float32, copy=False)
