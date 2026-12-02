"""Time dilation: the world slows down while the person keeps moving in real time.

The person and their trail always come from the live frame. Only the
background comes from the past: the world as it was at ``t - lag``,
re-rendered from where the camera is now, so the live person stands in a
slowed-down world that still lines up with them.

``WorldClock`` decides how far behind real time the world is.
"""

from __future__ import annotations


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
