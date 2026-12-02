"""Time dilation: the world slows down while the person keeps moving in real time.

The person and their trail always come from the live frame. Only the
background comes from the past: the world as it was at ``t - lag``,
re-rendered from where the camera is now, so the live person stands in a
slowed-down world that still lines up with them.

``WorldClock`` decides how far behind real time the world is.
``WorldBuffer`` keeps the recent frames and renders the world at any recent
moment, as the camera sees it now.
"""

from __future__ import annotations

import itertools
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .config import TIME_INTERP

_FILL = (0, 0, 0, 255)
"""Border value for 4-channel warps: no colour, and "show the live frame here"."""


class WorldClock:
    """How far the displayed world lags behind real time, in seconds.

    While engaged the world runs at ``scale`` times real speed, so the lag
    grows by ``(1 - scale)`` seconds per second, eased in with the toggle so
    the world slows smoothly. On release the world fast-forwards: the lag
    shrinks in step with the fade-out and reaches zero exactly when the
    effect is fully off. World time (``t - lag``) never runs backwards. The
    lag is capped at ``max_lag``, which bounds how many past frames are kept.
    """

    def __init__(self, scale: float = 0.25, max_lag: float = 4.0):
        self.scale = scale
        self.max_lag = max_lag
        self.reset()

    def reset(self) -> None:
        self.lag = 0.0
        self._k = 0.0
        """Eased engagement seen on the previous update."""
        self._release: tuple[float, float] | None = None
        """(lag, engagement) when the current fast-forward started."""

    @property
    def full(self) -> bool:
        return self.lag >= self.max_lag

    @property
    def heat(self) -> float:
        """How full the time buffer is, 0-1."""
        return min(1.0, self.lag / self.max_lag) if self.max_lag > 0 else 0.0

    def update(self, dt: float, k: float, active: bool) -> float:
        """Advance ``dt`` seconds of real time and return the new lag.

        ``k`` is the eased engagement (0-1) after this frame's toggle update,
        and ``active`` says whether the effect is switched on (fading in or
        fully on) rather than fading out.
        """
        if active:
            self._release = None
            slow = 1.0 - min(max(self.scale, 0.0), 1.0)
            self.lag = min(self.lag + k * slow * max(dt, 0.0), self.max_lag)
        elif self.lag > 0.0:
            if self._release is None:
                self._release = (self.lag, self._k)
            lag0, k0 = self._release
            self.lag = lag0 * min(k / k0, 1.0) if k0 > 1e-6 else 0.0
            if self.lag <= 0.0:
                self.lag, self._release = 0.0, None
        self._k = k
        return self.lag


@dataclass
class _Past:
    t: float
    img: np.ndarray
    """HxWx4 uint8: BGR plus the person mask (0-255)."""
    T: np.ndarray
    """3x3 homography: this frame's pixels -> the current frame's pixels."""
    n: int
    """Serial number, used to cache work per pair of frames."""


class WorldBuffer:
    """Recent frames, each with the homography that carries it into today's view.

    Every frame, the camera motion (previous -> current homography) is
    chained onto each stored frame, the same way the trail is kept anchored
    to the scene, so any past frame can be re-rendered from where the camera
    is now.

    ``render`` shows the world at a recent moment: the two stored frames
    around it are blended, optionally along their optical flow, and warped
    into the current view. Wherever a person was standing in those frames,
    or the past frames never saw, the live frame shows through instead. That
    hides the "ghost" of the person in the slowed world, and is correct
    wherever the person has since moved away; where they still are, the live
    person is composited on top anyway.
    """

    def __init__(self, interp: str = "flow", flow_width: int = 320):
        if interp not in TIME_INTERP:
            raise ValueError(f"unknown time interpolation {interp!r}; choose from {TIME_INTERP}")
        self.interp = interp
        self.flow_width = flow_width
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self._serial = itertools.count()
        self._grid: tuple[np.ndarray, np.ndarray] | None = None
        self._kernels: dict[int, np.ndarray] = {}
        self.reset()

    def reset(self) -> None:
        self._frames: deque[_Past] = deque()
        self._pair: tuple[int, int, np.ndarray, np.ndarray | None] | None = None
        """(a.n, b.n, a's image in b's coordinates, flow a -> b or None)."""
        self.ghost: np.ndarray | None = None
        """HxW float32 0-1: where the last render showed the live frame."""

    def __len__(self) -> int:
        return len(self._frames)

    # ---------------------------------------------------------------- storage
    def push(self, frame_bgr: np.ndarray, mask: np.ndarray, H: np.ndarray, t: float) -> None:
        """Store the current frame. ``H`` maps the previous frame's pixels to this one's."""
        if self._frames and self._frames[-1].img.shape[:2] != frame_bgr.shape[:2]:
            self.reset()
        if not np.array_equal(H, np.eye(3)):
            for p in self._frames:
                T = H @ p.T
                p.T = T / T[2, 2]
        img = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2BGRA)
        img[..., 3] = cv2.convertScaleAbs(mask, alpha=255.0)
        self._frames.append(_Past(float(t), img, np.eye(3), next(self._serial)))

    def trim(self, world_t: float) -> None:
        """Forget frames the world has moved past. World time never runs
        backwards, so only the last frame at or before ``world_t`` and the
        ones after it can still be shown."""
        while len(self._frames) > 1 and self._frames[1].t <= world_t:
            self._frames.popleft()

    # -------------------------------------------------------------- rendering
    def render(self, world_t: float, live_bgr: np.ndarray) -> np.ndarray:
        """The world at time ``world_t`` as the current camera sees it, with
        the person of that moment replaced by the live frame."""
        if not self._frames:
            self.ghost = None
            return live_bgr
        h, w = live_bgr.shape[:2]
        a, b, f = self._around(world_t)
        if b is None or self.interp == "nearest":
            p = a if b is None or f < 0.5 else b
            img = self._warp(p.img, p.T, (w, h))
        else:
            img = self._warp(self._between(a, b, f), b.T, (w, h))
        self.ghost = self._feather(img[..., 3])
        world = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return cv2.blendLinear(world, live_bgr, 1.0 - self.ghost, self.ghost)

    def _around(self, world_t: float) -> tuple[_Past, _Past | None, float]:
        """The stored frames just before and after ``world_t``, and how far
        between them it falls (0-1)."""
        frames = self._frames
        i = 0
        for k in range(1, len(frames)):
            if frames[k].t > world_t:
                break
            i = k
        a = frames[i]
        if i + 1 >= len(frames):
            return a, None, 0.0
        b = frames[i + 1]
        span = b.t - a.t
        f = min(max((world_t - a.t) / span, 0.0), 1.0) if span > 1e-9 else 1.0
        if f <= 1e-6:
            return a, None, 0.0
        return a, b, f

    def _between(self, a: _Past, b: _Past, f: float) -> np.ndarray:
        """The moment ``f`` of the way from ``a`` to ``b``, in ``b``'s
        coordinates. The mask channel covers every pixel that drew on a person."""
        A, flow = self._pair_for(a, b)
        B = b.img
        if flow is None:
            out = cv2.addWeighted(A, 1.0 - f, B, f, 0.0)
            out[..., 3] = np.maximum(A[..., 3], B[..., 3])
            return out
        # Motion-compensated in-between: push each image part of the way
        # along the flow (as AfterimageTrail does for in-between stamps).
        xs, ys = self._grid_for(B.shape[1], B.shape[0])
        fx, fy = flow[..., 0], flow[..., 1]
        a2 = cv2.remap(A, xs - f * fx, ys - f * fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=_FILL)
        b2 = cv2.remap(B, xs + (1.0 - f) * fx, ys + (1.0 - f) * fy, cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=_FILL)
        out = cv2.addWeighted(a2, 1.0 - f, b2, f, 0.0)
        out[..., 3] = np.maximum(np.maximum(A[..., 3], B[..., 3]), np.maximum(a2[..., 3], b2[..., 3]))
        return out

    def _pair_for(self, a: _Past, b: _Past) -> tuple[np.ndarray, np.ndarray | None]:
        """``a`` re-rendered in ``b``'s coordinates, plus the flow from it to
        ``b`` in flow mode. Both are fixed for a given pair (camera motion
        after ``b`` moves both frames alike), so they are computed once and
        reused while the slowed world lingers between the two frames."""
        if self._pair is not None and self._pair[:2] == (a.n, b.n):
            return self._pair[2], self._pair[3]
        h, w = b.img.shape[:2]
        rel = np.linalg.inv(b.T) @ a.T
        A = self._warp(a.img, rel / rel[2, 2], (w, h))
        flow = self._flow(A, b.img) if self.interp == "flow" else None
        self._pair = (a.n, b.n, A, flow)
        return A, flow

    def _flow(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        h, w = A.shape[:2]
        s = min(1.0, self.flow_width / w)
        size = (max(1, round(w * s)), max(1, round(h * s)))
        ga = cv2.resize(cv2.cvtColor(A, cv2.COLOR_BGRA2GRAY), size, interpolation=cv2.INTER_AREA)
        gb = cv2.resize(cv2.cvtColor(B, cv2.COLOR_BGRA2GRAY), size, interpolation=cv2.INTER_AREA)
        flow = self._dis.calc(ga, gb, None)
        return cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR) * (1.0 / s)

    @staticmethod
    def _warp(img: np.ndarray, T: np.ndarray, size: tuple[int, int]) -> np.ndarray:
        if img.shape[1::-1] == size and np.allclose(T, np.eye(3), atol=1e-9):
            return img
        return cv2.warpPerspective(img, T, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                   borderValue=_FILL)

    def _grid_for(self, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        if self._grid is None or self._grid[0].shape != (h, w):
            self._grid = tuple(np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)))
        return self._grid

    def _feather(self, mask8: np.ndarray) -> np.ndarray:
        """Grow the fill region a little (motion blur, mask error) and soften its edge."""
        r = max(2, round(mask8.shape[1] / 200))
        k = self._kernels.get(r)
        if k is None:
            k = self._kernels[r] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        soft = cv2.GaussianBlur(cv2.dilate(mask8, k), (0, 0), r / 2)
        return soft.astype(np.float32) * (1.0 / 255.0)
