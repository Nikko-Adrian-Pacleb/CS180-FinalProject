"""Smooth on/off toggling and timestamp schedules for recorded video."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class SmoothToggle:
    """A switch whose output glides between 0 and 1 instead of snapping."""

    def __init__(self, duration: float, active: bool = False):
        self.duration = max(0.0, duration)
        self.target = 1.0 if active else 0.0
        self.value = self.target

    @property
    def active(self) -> bool:
        return self.target > 0.5

    def toggle(self) -> None:
        self.target = 0.0 if self.active else 1.0

    def set(self, active: bool) -> None:
        self.target = 1.0 if active else 0.0

    def update(self, dt: float) -> float:
        if self.duration <= 0.0:
            self.value = self.target
        else:
            step = max(dt, 0.0) / self.duration
            if self.value < self.target:
                self.value = min(self.target, self.value + step)
            else:
                self.value = max(self.target, self.value - step)
        return self.eased

    @property
    def eased(self) -> float:
        return smoothstep(self.value)

    @property
    def idle(self) -> bool:
        """True when fully off and not transitioning."""
        return self.value <= 0.0 and self.target <= 0.0


_TS_RE = re.compile(r"^(?:(\d+):)?(?:(\d+):)?(\d+(?:\.\d*)?|\.\d+)$")


def parse_timestamp(text: str) -> float:
    """Parse '12', '12.5', '1:02.5', or '1:02:03.25' into seconds."""
    s = text.strip()
    m = _TS_RE.match(s)
    if not m:
        raise ValueError(f"invalid timestamp {text!r} (use SS, MM:SS or HH:MM:SS, decimals allowed)")
    a, b, sec = m.groups()
    if a is not None and b is not None:
        hours, minutes = int(a), int(b)
    elif a is not None:
        hours, minutes = 0, int(a)
    else:
        hours, minutes = 0, 0
    return hours * 3600 + minutes * 60 + float(sec)


@dataclass
class Schedule:
    """Time ranges (in seconds) during which the effect should be on."""

    ranges: list[tuple[float, float]] = field(default_factory=list)

    @classmethod
    def from_ranges(cls, spec: str) -> "Schedule":
        """Parse '1.5-4, 0:06-0:08.5, 12-end'."""
        ranges: list[tuple[float, float]] = []
        for part in filter(None, (p.strip() for p in spec.split(","))):
            if "-" not in part:
                raise ValueError(f"range {part!r} needs a start and end, e.g. 1.5-4")
            start_s, end_s = (x.strip() for x in part.split("-", 1))
            start = parse_timestamp(start_s) if start_s else 0.0
            end = float("inf") if end_s.lower() in ("", "end") else parse_timestamp(end_s)
            if end <= start:
                raise ValueError(f"range {part!r} ends before it starts")
            ranges.append((start, end))
        return cls(sorted(ranges))

    @classmethod
    def from_toggles(cls, spec: str, start_active: bool = False) -> "Schedule":
        """Parse '1.5, 4, 6' as moments the effect flips on/off."""
        times = sorted(parse_timestamp(p) for p in spec.split(",") if p.strip())
        edges = ([0.0] if start_active else []) + times
        ranges = [
            (edges[i], edges[i + 1] if i + 1 < len(edges) else float("inf"))
            for i in range(0, len(edges), 2)
        ]
        return cls([r for r in ranges if r[1] > r[0]])

    def active_at(self, t: float) -> bool:
        return any(start <= t < end for start, end in self.ranges)

    def describe(self) -> str:
        if not self.ranges:
            return "never"
        fmt = lambda x: "end" if x == float("inf") else f"{x:.2f}s"  # noqa: E731
        return ", ".join(f"{fmt(a)} -> {fmt(b)}" for a, b in self.ranges)
