"""Frame-by-frame Sandevistan pipeline shared by the live app and video mode."""

from __future__ import annotations

import time

import cv2
import numpy as np

from .config import EffectConfig
from .motion import CameraMotionEstimator, MotionEstimate
from .people import PersonTracker
from .segmentation import MaskRefiner, Segmenter
from .timeline import SmoothToggle
from .trail import AfterimageTrail


class SandevistanEffect:
    """segment -> estimate camera motion -> refine mask -> warp + extend trail
    -> grade background green -> composite trail -> put the person back on top.
    """

    def __init__(self, cfg: EffectConfig, segmenter: Segmenter, start_active: bool = False):
        self.cfg = cfg
        self.segmenter = segmenter
        self.tracker = PersonTracker()
        self.everyone: np.ndarray | None = None
        """Raw mask of all people this frame (the selected ones plus everybody else)."""
        self.toggle = SmoothToggle(cfg.transition, start_active)
        self.refiner = MaskRefiner(cfg.mask_dilate)
        self._rest_refiner = MaskRefiner(cfg.mask_dilate)
        self.others: np.ndarray | None = None
        """People who aren't chosen (background, but painted over the trail)."""
        self.motion = CameraMotionEstimator(cfg.motion_mode, cfg.feature_width, cfg.flow_width)
        self.trail = AfterimageTrail(cfg)
        self.phase = 0.0
        self.mask: np.ndarray | None = None
        self.last_motion: MotionEstimate | None = None
        self.timings: dict[str, float] = {}
        self._size: tuple[int, int] | None = None
        self._vignette: np.ndarray | None = None

    # ---------------------------------------------------------------- control
    @property
    def intensity(self) -> float:
        return self.toggle.eased

    def toggle_effect(self) -> None:
        self.toggle.toggle()

    def set_active(self, active: bool) -> None:
        self.toggle.set(active)

    def set_motion_mode(self, mode: str) -> None:
        self.cfg.motion_mode = mode
        self.motion.mode = mode

    def clear_trail(self) -> None:
        self.trail.reset()

    def select_people(self, points: list[tuple[float, float]], add: bool = False) -> None:
        """Apply the effect only to the people at these pixel coords (from the
        next frame on); everybody else is treated as background."""
        self.tracker.select(points, add)

    def select_nobody(self) -> None:
        """Nobody gets the effect: every person is treated as background."""
        self.tracker.select_nobody()

    def select_everyone(self) -> None:
        self.tracker.clear()

    def _reset_for_size(self, size: tuple[int, int]) -> None:
        self._size = size
        self.refiner.reset()
        self._rest_refiner.reset()
        self.motion.reset()
        self.tracker.forget_regions()
        self.trail.reset()
        w, h = size
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xs - w / 2) / (w / 2)) ** 2 + ((ys - h / 2) / (h / 2)) ** 2
        self._vignette = np.clip(1.0 - 0.28 * r2, 0.45, 1.0).astype(np.float32)

    # ---------------------------------------------------------------- process
    def process(self, frame_bgr: np.ndarray, timestamp_s: float, dt: float) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        if self._size != (w, h):
            self._reset_for_size((w, h))
        cfg = self.cfg
        tm = self.timings
        t0 = time.perf_counter()

        k = self.toggle.update(dt)
        engaged = not self.toggle.idle

        ts_ms = int(round(timestamp_s * 1000))
        raw = self.everyone = self.segmenter(frame_bgr, ts_ms)
        t1 = time.perf_counter()
        # Camera motion ignores *all* people, selected or not: anyone moving
        # would bias the background estimate.
        motion = self.motion.estimate(frame_bgr, raw, want_person_flow=engaged and cfg.interpolate)
        self.last_motion = motion
        if self.tracker.active or self.tracker.pending:  # someone (or nobody) was chosen
            share = self.tracker.update(frame_bgr, raw)
            if share is not None:
                raw = raw * share
        t2 = time.perf_counter()
        warp = None if motion.is_identity else motion.warp
        mask = self.refiner(raw, frame_bgr, warp)
        self.mask = mask
        self.others = None
        if raw is not self.everyone:
            everyone = self._rest_refiner(self.everyone, frame_bgr, warp)
            self.others = np.clip(everyone - mask, 0.0, 1.0)
        else:
            self._rest_refiner.reset()
        t3 = time.perf_counter()

        if engaged:
            self.trail.advance(motion)
            if cfg.trail_right:
                self.trail.drift(cfg.trail_right * w * dt)
            self.phase += dt * cfg.hue_speed
            self.trail.add(
                frame_bgr, mask, self.phase, strength=k, dt=dt,
                person_flow=motion.person_flow, flow_scale=motion.person_flow_scale,
            )
        else:
            self.trail.reset()
        t4 = time.perf_counter()

        out = self.composite(frame_bgr, mask, k, self.others)
        t5 = time.perf_counter()
        tm.update(segment=t1 - t0, motion=t2 - t1, mask=t3 - t2, trail=t4 - t3, composite=t5 - t4, total=t5 - t0)
        return out

    # -------------------------------------------------------------- rendering
    def grade_green(self, f: np.ndarray) -> np.ndarray:
        """Monochrome green grade of a float BGR image in [0, 1]."""
        luma = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        l = np.clip((luma - 0.03) * 1.25, 0.0, 1.0)
        l = l * (1.2 - 0.2 * l)  # lift mids a touch
        l *= self._vignette * self.cfg.bg_brightness
        b = 0.16 * l + 0.012
        g = 0.90 * l + 0.03
        r = 0.36 * l * l + 0.01
        return cv2.merge([b, g, r])

    def composite(self, frame_bgr: np.ndarray, mask: np.ndarray, k: float,
                  others: np.ndarray | None = None) -> np.ndarray:
        if k <= 1e-4:
            return frame_bgr
        cfg = self.cfg
        f = frame_bgr.astype(np.float32)
        f *= 1.0 / 255.0
        g = cfg.green_strength * k
        if g > 0:
            bg = self.grade_green(f)
            if g < 1.0:
                cv2.addWeighted(f, 1.0 - g, bg, g, 0.0, dst=bg)
        else:
            bg = f.copy()

        buf = self.trail.buf
        if buf is not None:
            # People who aren't chosen are background, but they stand in front
            # of the trail: an afterimage laid down while they were merged
            # with the chosen person mustn't cover them.
            graded = bg.copy() if others is not None else None
            color = buf[..., :3]
            bg *= 1.0 - buf[..., 3:] * k
            bg += color * k
            if cfg.glow_strength > 0:
                self._add_glow(bg, color, mask, k)
            if graded is not None:
                graded -= bg
                graded *= others[..., None]
                bg += graded

        # The person is always their real self: out = bg + (f - bg) * mask.
        f -= bg
        f *= mask[..., None]
        f += bg
        return cv2.convertScaleAbs(f, alpha=255.0)

    def _add_glow(self, bg: np.ndarray, color: np.ndarray, mask: np.ndarray, k: float) -> None:
        """Screen-blend a bloom of the visible trail into ``bg`` in place."""
        h, w = mask.shape
        s = 0.25
        sw, sh = max(1, int(w * s)), max(1, int(h * s))
        src = cv2.resize(color, (sw, sh), interpolation=cv2.INTER_AREA)
        # Only the visible trail glows; the stamp hidden under the person
        # would otherwise put a halo around someone standing still.
        vis = 1.0 - cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA)
        src *= vis[..., None]
        glow = cv2.GaussianBlur(src, (0, 0), max(1.5, sw / 90.0))
        glow = np.clip(glow * (self.cfg.glow_strength * k), 0.0, 1.0)
        glow = cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR)
        # screen: 1 - (1 - bg)(1 - glow)  ==  bg + glow * (1 - bg)
        bg += glow * (1.0 - bg)


def render_debug(frame_bgr: np.ndarray, effect: SandevistanEffect) -> np.ndarray:
    """Overlay the person mask (magenta), people not selected (cyan) and
    background flow tracks (green)."""
    out = frame_bgr.copy()
    if effect.tracker.active and effect.everyone is not None and effect.mask is not None:
        rest = np.clip(effect.everyone - effect.mask, 0.0, 1.0)
        tint = np.zeros_like(out)
        tint[..., 0] = 255
        tint[..., 1] = 220
        m = (rest * 0.45)[..., None]
        out = (out * (1 - m) + tint * m).astype(np.uint8)
    if effect.mask is not None:
        tint = np.zeros_like(out)
        tint[..., 0] = 255
        tint[..., 2] = 255
        m = (effect.mask * 0.45)[..., None]
        out = (out * (1 - m) + tint * m).astype(np.uint8)
    mo = effect.last_motion
    if mo is not None and mo.tracks is not None:
        a, b = mo.tracks
        for (x0, y0), (x1, y1) in zip(a[::2], b[::2]):
            p0 = (int(x0), int(y0))
            p1 = (int(x0 + (x1 - x0) * 4), int(y0 + (y1 - y0) * 4))  # exaggerate for visibility
            cv2.line(out, p0, p1, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.circle(out, p0, 2, (0, 255, 0), -1, cv2.LINE_AA)
    return out
