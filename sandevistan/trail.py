"""The afterimage trail: when to drop a copy, how long it lives, what hue it has.

Each afterimage is a cropped cut-out of the subject plus the homography that
places it on the world canvas. Nothing here knows about the camera: the
renderer re-projects every afterimage into whatever view it is drawing.

Spawn policies (TrailConfig.spawn):
  "time"      a copy every `interval` frames. Simple baseline; copies pile up
              when the subject stands still and spread unevenly when speed changes.
  "distance"  a copy each time the subject has travelled `spacing` subject
              heights ON THE CANVAS. Even spacing like the show, nothing when
              standing still, and a camera pan cannot trigger copies because the
              canvas position does not change when only the camera moves.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .color import luminance
from .config import LookConfig, TrailConfig
from .look import rim_from_alpha
from .registration.homography import apply_h, translation


@dataclass
class Afterimage:
    pm_rgb: np.ndarray    # (h, w, 3) premultiplied linear RGB of the cut-out
    pm_lum: np.ndarray    # (h, w) premultiplied, gain-adjusted luminance (what gets tinted)
    alpha: np.ndarray     # (h, w)
    rim: np.ndarray       # (h, w) emissive outline intensity
    H: np.ndarray         # crop pixels -> canvas
    born: int             # frame index at spawn
    index: int            # running copy number (for hue_mode="index")
    anchor: np.ndarray    # subject centroid on the canvas at spawn


def subject_stats(alpha: np.ndarray):
    """Bounding box and centroid of the matte, or None if it is empty.
    Returns dict(x0, y0, x1, y1, cx, cy, area) in frame pixels (area as a fraction)."""
    x, y, w, h = cv2.boundingRect((alpha > 0.25).astype(np.uint8))
    m = cv2.moments(alpha)
    if w == 0 or h == 0 or m["m00"] < 1e-6:
        return None
    return {"x0": x, "y0": y, "x1": x + w, "y1": y + h,
            "cx": m["m10"] / m["m00"], "cy": m["m01"] / m["m00"], "area": m["m00"] / alpha.size}


class Trail:
    def __init__(self, cfg: TrailConfig, look: LookConfig, fps: float, rim_sigma: float = 2.0, hue_offset: float = 0.0):
        self.cfg, self.look, self.fps = cfg, look, fps
        self.rim_sigma, self.hue_offset = rim_sigma, hue_offset
        self.life = max(1.0, cfg.lifetime * fps)          # lifetime in frames
        self.items: list[Afterimage] = []
        self.count = 0
        self.speed = 0.0                                  # smoothed, subject heights / second
        self.stats = None                                 # subject_stats of the latest frame
        self._last_spawn_t = None
        self._last_spawn_anchor = None
        self._prev_anchor = None

    # ------------------------------------------------------------------
    def update(self, t: int, rgb_lin: np.ndarray, alpha: np.ndarray, H: np.ndarray | None = None):
        """Feed frame t. Spawns an afterimage if the policy says so; returns it or None."""
        H = np.eye(3) if H is None else H
        self.items = [a for a in self.items if t - a.born < self.life]
        self.stats = st = subject_stats(alpha)
        if st is None or st["area"] < self.cfg.min_area or self.cfg.max_count <= 0:
            self._prev_anchor = None
            return None

        # Position and size measured on the canvas, so camera motion cancels out.
        anchor = apply_h(H, (st["cx"], st["cy"]))
        top, bottom = apply_h(H, [(st["cx"], st["y0"]), (st["cx"], st["y1"])])
        height = max(1.0, float(np.linalg.norm(bottom - top)))
        if self._prev_anchor is not None:
            v = float(np.linalg.norm(anchor - self._prev_anchor)) / height * self.fps
            self.speed = 0.6 * self.speed + 0.4 * v
        self._prev_anchor = anchor

        if self.cfg.spawn == "time":
            due = self._last_spawn_t is None or t - self._last_spawn_t >= self.cfg.interval
        else:
            if self._last_spawn_anchor is None:           # first sighting: remember, do not spawn
                self._last_spawn_anchor = anchor
            due = float(np.linalg.norm(anchor - self._last_spawn_anchor)) >= self.cfg.spacing * height
        if not due or self.speed < self.cfg.min_speed:
            return None

        item = self._cut(t, rgb_lin, alpha, H, st, anchor)
        self.items.append(item)
        self.items = self.items[-self.cfg.max_count:]
        self._last_spawn_t, self._last_spawn_anchor = t, anchor
        return item

    def _cut(self, t, rgb_lin, alpha, H, st, anchor) -> Afterimage:
        """Crop the subject (with a margin so the rim and soft edges are not clipped)."""
        fh, fw = alpha.shape
        m = int(np.ceil(self.rim_sigma * 8)) + 2
        x0, y0 = max(st["x0"] - m, 0), max(st["y0"] - m, 0)
        x1, y1 = min(st["x1"] + m, fw), min(st["y1"] + m, fh)
        a = alpha[y0:y1, x0:x1].astype(np.float32)
        rgb = rgb_lin[y0:y1, x0:x1]
        lum = luminance(rgb) * self.look.tint_gain + self.look.tint_lift
        item = Afterimage(pm_rgb=rgb * a[..., None], pm_lum=(lum * a).astype(np.float32), alpha=a,
                          rim=rim_from_alpha(a, self.rim_sigma), H=H @ translation(x0, y0),
                          born=t, index=self.count, anchor=anchor)
        self.count += 1
        return item

    # ------------------------------------------------------------------
    def alive(self, t: int):
        """[(afterimage, opacity, hue)] for frame t, oldest first."""
        out = []
        for a in self.items:
            age = (t - a.born) / self.life
            if not 0.0 <= age < 1.0:
                continue
            opacity = self.cfg.opacity * (1.0 - age) ** self.cfg.fade_gamma
            if self.cfg.hue_mode == "index":
                hue = self.cfg.hue_start + self.cfg.hue_step * a.index
            else:
                hue = self.cfg.hue_start + self.cfg.hue_range * age
            out.append((a, opacity, (hue + self.hue_offset) % 1.0))
        return out
