"""The afterimage trail: a world-anchored, continuously fading color buffer.

Rather than keeping a handful of discrete snapshots (which leave visible
gaps and color jumps when the person moves fast), every frame lays a tinted
copy of the person into a premultiplied RGBA accumulation buffer:

    buffer = stamp * a + buffer * (1 - a)

Before each new stamp the buffer is warped by the camera motion (so old
afterimages stay attached to the scene and share its perspective) and faded
by a time-based exponential decay (so trail length doesn't depend on FPS).

When the person moves more than a few pixels between frames, in-between
stamps are synthesized along their optical flow, with color interpolated in
palette phase, so the trail is one continuous ribbon of color.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

from .config import EffectConfig
from .motion import MotionEstimate
from .palette import palette_color


def _smoothstep_arr(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


Box = tuple[int, int, int, int]  # x0, y0, x1, y1


def _bbox(m: np.ndarray, pad: int) -> Box | None:
    x, y, bw, bh = cv2.boundingRect((m > 0.02).astype(np.uint8))
    if bw == 0 or bh == 0:
        return None
    h, w = m.shape[:2]
    return _pad((x, y, x + bw, y + bh), pad, w, h)


def _pad(b: Box, pad: int, w: int, h: int) -> Box:
    return (max(0, b[0] - pad), max(0, b[1] - pad), min(w, b[2] + pad), min(h, b[3] + pad))


def _union(a: Box, b: Box) -> Box:
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _centroid(m: np.ndarray) -> np.ndarray | None:
    mom = cv2.moments(m, binaryImage=False)
    if mom["m00"] < 1e-3:
        return None
    return np.array([mom["m10"] / mom["m00"], mom["m01"] / mom["m00"]], np.float32)


class _Echo:
    """One kept afterimage: a premultiplied RGBA crop and the homography that
    places it in the current frame (updated as the camera moves)."""

    __slots__ = ("rgba", "H")

    def __init__(self, rgba: np.ndarray, H: np.ndarray):
        self.rgba, self.H = rgba, H

    def draw_into(self, buf: np.ndarray, w: int, h: int) -> None:
        ch, cw = self.rgba.shape[:2]
        corners = np.array([[0, 0], [cw, 0], [cw, ch], [0, ch]], np.float32).reshape(-1, 1, 2)
        pts = cv2.perspectiveTransform(corners, self.H).reshape(-1, 2)
        x0, y0 = np.floor(pts.min(0)).astype(int)
        x1, y1 = np.ceil(pts.max(0)).astype(int)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            return  # moved out of view
        if np.allclose(self.H[:2, :2], np.eye(2)) and np.allclose(self.H[2], [0, 0, 1]) \
                and np.allclose(self.H[:2, 2], np.round(self.H[:2, 2])):
            tx, ty = int(round(self.H[0, 2])), int(round(self.H[1, 2]))  # static camera: plain copy
            src = self.rgba[y0 - ty:y1 - ty, x0 - tx:x1 - tx]
        else:
            shift = np.array([[1.0, 0.0, -x0], [0.0, 1.0, -y0], [0.0, 0.0, 1.0]])
            src = cv2.warpPerspective(self.rgba, shift @ self.H, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR,
                                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        roi = buf[y0:y1, x0:x1]
        roi *= 1.0 - src[..., 3:]
        roi += src


class AfterimageTrail:
    def __init__(self, cfg: EffectConfig):
        self.cfg = cfg
        self._grid: tuple[np.ndarray, np.ndarray] | None = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.reset()

    def reset(self) -> None:
        self.buf: np.ndarray | None = None
        """HxWx4 float32: premultiplied BGR in [..., :3], coverage in [..., 3]."""
        self._prev: np.ndarray | None = None
        """HxWx2 (luma, mask) of the last stamp, kept in current-frame coords."""
        self._prev_phase = 0.0
        self.last_inbetweens = 0
        self._since_stamp: float | None = None
        self._drift_carry = 0.0
        """Fraction of a pixel of drift not applied yet (continuous ribbon)."""
        """Seconds since the last afterimage, when they are spaced out (``echo_every``)."""
        self.echoes: list[_Echo] = []
        """Spaced-out mode: the kept afterimages, oldest first."""

    # ------------------------------------------------------------------ motion
    def drift(self, dx: float) -> None:
        """Slide the whole trail ``dx`` pixels to the right (left if negative),
        as if the world were moving past a camera that travels with the person."""
        if dx == 0.0:
            return
        if self.cfg.echo_every > 0:
            T = np.array([[1.0, 0.0, dx], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
            for e in self.echoes:  # exact: just part of each echo's placement
                e.H = T @ e.H
            return
        # Whole-pixel shifts with the remainder carried over, so repeated
        # sub-pixel resampling doesn't slowly blur the trail.
        self._drift_carry += dx
        n = int(self._drift_carry)
        if n == 0:
            return
        self._drift_carry -= n
        for name in ("buf", "_prev"):
            a = getattr(self, name)
            if a is None:
                continue
            out = np.zeros_like(a)
            if n > 0:
                out[:, n:] = a[:, :-n] if n < a.shape[1] else 0
            else:
                out[:, :n] = a[:, -n:] if -n < a.shape[1] else 0
            setattr(self, name, out)

    def advance(self, motion: MotionEstimate) -> None:
        """Carry the trail into the current frame's coordinates."""
        if motion.is_identity:
            return
        if self.cfg.echo_every > 0:
            for e in self.echoes:  # cheap: just compose the camera motion into each echo's placement
                e.H = motion.H @ e.H
            return
        if self.buf is not None:
            self.buf = motion.warp(self.buf)
        if self._prev is not None:
            self._prev = motion.warp(self._prev)

    # ----------------------------------------------------------------- stamps
    def add(
        self,
        frame_bgr: np.ndarray,
        mask: np.ndarray,
        phase: float,
        strength: float,
        dt: float,
        person_flow: np.ndarray | None = None,
        flow_scale: float = 1.0,
    ) -> None:
        h, w = mask.shape
        if self.buf is None or self.buf.shape[:2] != (h, w):
            self.buf = np.zeros((h, w, 4), np.float32)
            self._prev = None
        luma = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) * (1.0 / 255.0)
        if self.cfg.echo_every > 0:
            self._add_spaced(luma, mask, phase, strength, dt)
            return
        cur = cv2.merge([luma, mask.astype(np.float32)])

        # Each stamp: (box, luma, mask, phase), with luma/mask cropped to box.
        stamps: list[tuple[Box, np.ndarray, np.ndarray, float]] = []
        self.last_inbetweens = 0
        cur_box = _bbox(mask, 4)
        if cur_box and self.cfg.interpolate and self._prev is not None and person_flow is not None:
            prev_box = _bbox(self._prev[..., 1], 4)
            if prev_box:
                n, flow = self._plan_inbetweens(person_flow, flow_scale, mask, (w, h))
                self.last_inbetweens = n
                box = _pad(_union(prev_box, cur_box), 8, w, h)
                for i in range(1, n + 1):
                    t = i / (n + 1)
                    ph = self._prev_phase + (phase - self._prev_phase) * t
                    stamps.append((box, *self._interpolate(self._prev, cur, flow, t, box), ph))
        if cur_box:
            x0, y0, x1, y1 = cur_box
            stamps.append((cur_box, luma[y0:y1, x0:x1], mask[y0:y1, x0:x1], phase))

        # Time-based exponential fade, applied once to the whole buffer. Each
        # stamp is pre-faded by the share of this frame's decay that comes
        # after its own moment in time, which is exactly equivalent to fading
        # between sub-stamps but only touches the person's neighbourhood.
        decay = 0.5 ** (max(dt, 0.0) / max(self.cfg.trail_half_life, 1e-3))
        np.multiply(self.buf, decay, out=self.buf)
        d_sub = decay ** (1.0 / max(len(stamps), 1))
        for j, (box, lm, mk, ph) in enumerate(stamps):
            self._composite_stamp(box, lm, mk, ph, strength, d_sub ** (len(stamps) - 1 - j))

        self._prev = cur
        self._prev_phase = phase

    def _add_spaced(self, luma: np.ndarray, mask: np.ndarray, phase: float, strength: float, dt: float) -> None:
        """Anime-style afterimages: a copy every ``echo_every`` seconds (so they
        spread out when the person moves fast), each kept at full strength,
        and only the newest ``echo_count`` kept. No in-betweens: the gaps are
        the point. The buffer is rebuilt from the kept copies every frame."""
        self.last_inbetweens = 0
        every = self.cfg.echo_every
        due = self._since_stamp is None
        if not due:
            self._since_stamp += max(dt, 0.0)
            if self._since_stamp + 1e-6 >= every:
                self._since_stamp = min(self._since_stamp - every, every)  # keep the rhythm steady
                due = True
        else:
            self._since_stamp = 0.0
        if due:
            box = _bbox(mask, 4)
            if box:
                x0, y0, x1, y1 = box
                rgb, a = self._stamp(luma[y0:y1, x0:x1], mask[y0:y1, x0:x1], phase, strength)
                H = np.array([[1.0, 0.0, x0], [0.0, 1.0, y0], [0.0, 0.0, 1.0]])
                self.echoes.append(_Echo(np.dstack([rgb * a, a]).astype(np.float32), H))
                del self.echoes[:-max(1, self.cfg.echo_count)]
        self.buf[...] = 0.0
        h, w = self.buf.shape[:2]
        for e in self.echoes:
            e.draw_into(self.buf, w, h)

    def _composite_stamp(self, box: Box, luma: np.ndarray, mask: np.ndarray, phase: float,
                         strength: float, fade: float) -> None:
        tinted, a = self._stamp(luma, mask, phase, strength)
        x0, y0, x1, y1 = box
        roi = self.buf[y0:y1, x0:x1]
        keep = 1.0 - a
        roi[..., :3] = tinted * (a * fade) + roi[..., :3] * keep
        roi[..., 3:] = a * fade + roi[..., 3:] * keep

    def _stamp(self, luma: np.ndarray, mask: np.ndarray, phase: float, strength: float):
        """Tinted color and opacity of one afterimage (not premultiplied)."""
        cfg = self.cfg
        color = palette_color(cfg.palette, phase)
        shade = (0.22 + 0.95 * luma) * cfg.echo_brightness  # keep the person's shading/detail inside the tint
        tinted = shade[..., None] * color
        if cfg.tint_strength < 1.0:
            tinted = luma[..., None] + (tinted - luma[..., None]) * cfg.tint_strength
        if cfg.rim_strength > 0:
            # Inner rim only: it sits under a stationary person instead of
            # drawing a halo around them, and outlines each afterimage.
            rim = np.clip(mask - cv2.erode(mask, self._kernel), 0.0, 1.0)
            tinted += (rim * cfg.rim_strength)[..., None] * color
        a = np.clip(mask * (cfg.stamp_opacity * strength), 0.0, 1.0)[..., None]
        return tinted, a

    # ------------------------------------------------------------ in-betweens
    def _grid_for(self, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        if self._grid is None or self._grid[0].shape != (h, w):
            xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
            self._grid = (xs, ys)
        return self._grid

    def _plan_inbetweens(
        self, flow: np.ndarray, scale: float, cur_mask: np.ndarray, size: tuple[int, int]
    ) -> tuple[int, np.ndarray | None]:
        """Decide how many in-between stamps are needed and build the
        full-resolution flow field that carries the previous silhouette to the
        current one."""
        w, h = size
        fh, fw = flow.shape[:2]
        prev_m = cv2.resize(self._prev[..., 1], (fw, fh), interpolation=cv2.INTER_AREA)
        cur_m = cv2.resize(cur_mask, (fw, fh), interpolation=cv2.INTER_AREA)
        sel = prev_m > 0.5
        if sel.sum() < 12:
            return 0, None
        vecs = flow[sel]
        d_flow = np.median(vecs, axis=0)
        c0, c1 = _centroid(prev_m), _centroid(cur_m)
        d_cent = (c1 - c0) if (c0 is not None and c1 is not None) else d_flow
        if np.linalg.norm(d_cent) > 0.25 * fw:
            return 0, None  # a jump that big is a segmentation glitch, not motion

        if np.linalg.norm(d_flow - d_cent) > max(3.0, 0.5 * float(np.linalg.norm(d_cent))):
            # Optical flow lost track (motion too fast / motion blur): fall back
            # to the silhouette's overall displacement.
            field = np.empty((fh, fw, 2), np.float32)
            field[...] = d_cent
            disp = float(np.linalg.norm(d_cent))
        else:
            # Spread the person's flow over the gap between the two silhouettes
            # (normalized convolution), so pixels in between move with them.
            mags = np.linalg.norm(vecs, axis=1)
            disp = float(np.percentile(mags, 90))
            sigma = max(2.0, 0.6 * disp)
            wgt = sel.astype(np.float32)
            num = cv2.GaussianBlur(flow * wgt[..., None], (0, 0), sigma)
            den = cv2.GaussianBlur(wgt, (0, 0), sigma)[..., None]
            spread = num / np.maximum(den, 1e-4)
            alpha = np.clip(den / 0.05, 0.0, 1.0)
            field = (spread * alpha + d_flow * (1.0 - alpha)).astype(np.float32)

        disp_full = disp / scale
        n = int(np.clip(math.ceil(disp_full / self.cfg.inbetween_spacing) - 1, 0, self.cfg.max_inbetweens))
        if n == 0:
            return 0, None
        full = cv2.resize(field, (w, h), interpolation=cv2.INTER_LINEAR) * (1.0 / scale)
        return n, full

    def _interpolate(self, prev: np.ndarray, cur: np.ndarray, flow: np.ndarray, t: float,
                     box: Box) -> tuple[np.ndarray, np.ndarray]:
        """Motion-compensated (luma, mask) at fraction ``t`` between prev and
        cur, rendered for the pixels in ``box``."""
        h, w = flow.shape[:2]
        x0, y0, x1, y1 = box
        xs, ys = self._grid_for(w, h)
        xs, ys = xs[y0:y1, x0:x1], ys[y0:y1, x0:x1]
        fx, fy = flow[y0:y1, x0:x1, 0], flow[y0:y1, x0:x1, 1]
        a = cv2.remap(prev, xs - t * fx, ys - t * fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        b = cv2.remap(cur, xs + (1 - t) * fx, ys + (1 - t) * fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        wa = (1.0 - t) * a[..., 1]
        wb = t * b[..., 1]
        wsum = wa + wb
        luma = (a[..., 0] * wa + b[..., 0] * wb) / np.maximum(wsum, 1e-4)
        mask = _smoothstep_arr(0.08, 0.6, wsum)
        return luma.astype(np.float32), mask.astype(np.float32)
