"""Frame-by-frame Sandevistan pipeline shared by the live app and video mode."""

from __future__ import annotations

import time

import cv2
import numpy as np

from .config import EffectConfig
from .motion import CameraMotionEstimator, MotionEstimate
from .segmentation import MaskRefiner, Segmenter
from .timeline import SmoothToggle
from .timewarp import WorldBuffer, WorldClock
from .trail import AfterimageTrail


class SandevistanEffect:
    """segment -> estimate camera motion -> refine mask -> slow the world down
    -> warp + extend trail -> grade the (slowed) background green -> composite
    trail -> put the live person back on top.
    """

    def __init__(self, cfg: EffectConfig, segmenter: Segmenter, start_active: bool = False):
        self.cfg = cfg
        self.segmenter = segmenter
        self.toggle = SmoothToggle(cfg.transition, start_active)
        self.refiner = MaskRefiner(cfg.mask_dilate)
        self.motion = CameraMotionEstimator(cfg.motion_mode, cfg.feature_width, cfg.flow_width)
        self.trail = AfterimageTrail(cfg)
        self.clock = WorldClock(cfg.time_scale, cfg.max_lag)
        self.world = WorldBuffer(cfg.time_interp, cfg.flow_width)
        self.world_frame: np.ndarray | None = None
        """Background source of the last frame: the slowed world, or the live frame."""
        self.overheated = False
        """Latched when the world falls ``max_lag`` behind; see ``process``."""
        self._requested = start_active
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
        if self.overheated:
            return  # cooling down: wait for the world to catch up
        self._requested = not self._requested

    def set_active(self, active: bool) -> None:
        self._requested = bool(active)

    def set_motion_mode(self, mode: str) -> None:
        self.cfg.motion_mode = mode
        self.motion.mode = mode

    def set_time_scale(self, scale: float) -> None:
        self.cfg.time_scale = scale
        self.clock.scale = scale

    def clear_trail(self) -> None:
        self.trail.reset()

    def _reset_for_size(self, size: tuple[int, int]) -> None:
        self._size = size
        self.refiner.reset()
        self.motion.reset()
        self.trail.reset()
        self.clock.reset()
        self.world.reset()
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

        # After an overheat the effect stays off until the world has caught up
        # and nothing is asking for it (Space released / the video range over).
        if self.overheated and self.clock.lag <= 0.0 and not self._requested:
            self.overheated = False
        self.toggle.set(self._requested and not self.overheated)
        k = self.toggle.update(dt)
        engaged = not self.toggle.idle

        raw = self.segmenter(frame_bgr, int(round(timestamp_s * 1000)))
        t1 = time.perf_counter()
        motion = self.motion.estimate(frame_bgr, raw, want_person_flow=engaged and cfg.interpolate)
        self.last_motion = motion
        t2 = time.perf_counter()
        mask = self.refiner(raw, frame_bgr, None if motion.is_identity else motion.warp)
        self.mask = mask
        t3 = time.perf_counter()
        world = self._bend_time(frame_bgr, mask, motion, timestamp_s, dt, k, engaged)
        t3b = time.perf_counter()

        if engaged:
            self.trail.advance(motion)
            self.phase += dt * cfg.hue_speed
            self.trail.add(
                frame_bgr, mask, self.phase, strength=k, dt=dt,
                person_flow=motion.person_flow, flow_scale=motion.person_flow_scale,
            )
        else:
            self.trail.reset()
        t4 = time.perf_counter()

        out = self.composite(frame_bgr, mask, k, world)
        t5 = time.perf_counter()
        tm.update(segment=t1 - t0, motion=t2 - t1, mask=t3 - t2, time=t3b - t3, trail=t4 - t3b,
                  composite=t5 - t4, total=t5 - t0)
        return out

    def _bend_time(self, frame_bgr: np.ndarray, mask: np.ndarray, motion: MotionEstimate,
                   timestamp_s: float, dt: float, k: float, engaged: bool) -> np.ndarray:
        """Advance the world clock and return the background source: the world
        ``lag`` seconds ago re-rendered from the current camera, or the live
        frame when the world isn't behind."""
        lag = self.clock.update(dt, k, self.toggle.active)
        if self.clock.full and self.toggle.active:
            # Overheat: shut off (the world fast-forwards back during the fade)
            # and stay off until the latch lets go.
            self.overheated = True
            self._requested = False
            self.toggle.set(False)
        world_t = timestamp_s - lag
        if (engaged and self.cfg.time_scale < 1.0) or lag > 0.0:
            self.world.push(frame_bgr, mask, motion.H, timestamp_s)
            self.world.trim(world_t)
        elif len(self.world):
            self.world.reset()
        if lag > 1e-3:
            self.world_frame = self.world.render(world_t, frame_bgr)
        else:
            self.world.ghost = None
            self.world_frame = frame_bgr
        return self.world_frame

    # -------------------------------------------------------------- rendering
    def grade_green(self, f: np.ndarray) -> np.ndarray:
        """Monochrome neon-green grade of a float BGR image in [0, 1]."""
        luma = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        l = np.clip((luma - 0.03) * 1.25, 0.0, 1.0)
        l = l * (1.2 - 0.2 * l)  # lift mids a touch
        l *= self._vignette
        b = 0.10 * l + 0.012
        g = 0.95 * l + 0.035
        r = 0.32 * l * l + 0.008
        return cv2.merge([b, g, r])

    def composite(self, frame_bgr: np.ndarray, mask: np.ndarray, k: float,
                  world_bgr: np.ndarray | None = None) -> np.ndarray:
        """Grade ``world_bgr`` (the background source, default: the live
        frame) green, lay the trail over it, and put the live person on top."""
        if k <= 1e-4:
            return frame_bgr
        cfg = self.cfg
        f = frame_bgr.astype(np.float32)
        f *= 1.0 / 255.0
        if world_bgr is None or world_bgr is frame_bgr:
            base = f
        else:
            base = world_bgr.astype(np.float32)
            base *= 1.0 / 255.0
        g = cfg.green_strength * k
        if g > 0:
            bg = self.grade_green(base)
            if g < 1.0:
                cv2.addWeighted(base, 1.0 - g, bg, g, 0.0, dst=bg)
        else:
            bg = base.copy()

        buf = self.trail.buf
        if buf is not None:
            color = buf[..., :3]
            bg *= 1.0 - buf[..., 3:] * k
            bg += color * k
            if cfg.glow_strength > 0:
                self._add_glow(bg, color, mask, k)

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
    """Overlay the person mask (magenta), where the live frame fills the slowed
    world (cyan) and background flow tracks (green)."""
    out = frame_bgr.copy()
    if effect.mask is not None:
        tint = np.zeros_like(out)
        tint[..., 0] = 255
        tint[..., 2] = 255
        m = (effect.mask * 0.45)[..., None]
        out = (out * (1 - m) + tint * m).astype(np.uint8)
    ghost = effect.world.ghost
    if ghost is not None and ghost.shape == out.shape[:2]:
        m = (ghost * 0.4)[..., None]
        out = (out * (1 - m) + np.array([255, 255, 0], np.float32) * m).astype(np.uint8)
    mo = effect.last_motion
    if mo is not None and mo.tracks is not None:
        a, b = mo.tracks
        for (x0, y0), (x1, y1) in zip(a[::2], b[::2]):
            p0 = (int(x0), int(y0))
            p1 = (int(x0 + (x1 - x0) * 4), int(y0 + (y1 - y0) * 4))  # exaggerate for visibility
            cv2.line(out, p0, p1, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.circle(out, p0, 2, (0, 255, 0), -1, cv2.LINE_AA)
    return out
