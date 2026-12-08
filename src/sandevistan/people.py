"""Applying the effect to chosen people only.

The person segmenter gives one mask that covers *everyone*. The mask is never
edited here: it is split into its separate blobs, and each blob as a whole
either gets the effect (it's the chosen person) or becomes background. While
people touch or overlap they form one blob, which then gets the effect as a
whole until they separate again.

Following the chosen person from frame to frame:

* **Apart.** Last frame's blob labels ("chosen", "someone else", or "both,
  merged") are carried along dense optical flow onto this frame's blobs, and
  each blob takes the label that lands on it. A head or hand that briefly
  splits off its body gets the label that landed on it too.
* **Separating.** When a merged blob splits, the piece that looks most like
  the chosen person gets them back. "Looks like" is a color histogram of
  their pixels, learned only while they were apart; it doesn't care about
  pose or position, so it works after they have spun around each other.
* **New blobs** (someone walking in, a stray false positive on the wall) are
  background, unless the chosen person has gone missing and the new blob is
  person-sized with their colors.

Nothing here needs to see a face or a pose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import cv2
import numpy as np

Point = tuple[float, float]


def _work_size(w: int, h: int, work_width: int) -> tuple[int, int]:
    s = min(1.0, work_width / w)
    return max(1, round(w * s)), max(1, round(h * s))


def _shrink(m: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if m.shape[1::-1] == size:
        return m.astype(np.float32, copy=False)
    return cv2.resize(m.astype(np.float32, copy=False), size, interpolation=cv2.INTER_AREA)



def person_blobs(everyone: np.ndarray) -> tuple[int, np.ndarray]:
    """Label the separate person-shaped blobs of a (work-res) people mask.
    Returns (count + 1, label image) like cv2.connectedComponents; specks are dropped."""
    pb = (everyone > 0.5).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(pb, connectivity=8)
    min_area = 0.0015 * pb.size
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < min_area:
            labels[labels == k] = 0
    return n, labels


def blob_at(labels: np.ndarray, x: float, y: float, reach: float) -> int | None:
    """Label of the blob under (or within ``reach`` px of) work-res point (x, y)."""
    h, w = labels.shape
    xi, yi = int(np.clip(round(x), 0, w - 1)), int(np.clip(round(y), 0, h - 1))
    if labels[yi, xi]:
        return int(labels[yi, xi])
    r = int(np.ceil(reach))
    y0, y1, x0, x1 = max(0, yi - r), min(h, yi + r + 1), max(0, xi - r), min(w, xi + r + 1)
    ys, xs = np.nonzero(labels[y0:y1, x0:x1])
    if len(xs) == 0:
        return None
    d = (xs + x0 - xi) ** 2 + (ys + y0 - yi) ** 2
    k = int(np.argmin(d))
    return int(labels[ys[k] + y0, xs[k] + x0]) if d[k] <= reach * reach else None


def to_full(p: np.ndarray, people: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Upsample a work-res label map defined on ``people`` pixels to full
    resolution, extending it a little past the mask's edge so the soft edges
    of the full-res mask keep the label of the person they belong to."""
    pf = people.astype(np.float32)
    num = cv2.GaussianBlur(p * pf, (0, 0), 2.0)
    den = cv2.GaussianBlur(pf, (0, 0), 2.0)
    filled = np.where(den > 1e-3, num / np.maximum(den, 1e-3), 0.0).astype(np.float32)
    return cv2.resize(filled, size, interpolation=cv2.INTER_LINEAR)


def anchor_point(mask: np.ndarray) -> Point:
    """A point deep inside a mask (farthest from its edge): a stable way to
    say "this person" that doesn't depend on where exactly you clicked."""
    inside = (mask > 0.5).astype(np.uint8)
    if not inside.any():
        ys, xs = np.unravel_index(int(np.argmax(mask)), mask.shape)
        return float(xs), float(ys)
    d = cv2.distanceTransform(inside, cv2.DIST_L2, 3)
    ys, xs = np.unravel_index(int(np.argmax(d)), d.shape)
    return float(xs), float(ys)



BINS = 8
CHOSEN, OTHER, BOTH = 1, 2, 3


def _color_index(img_bgr: np.ndarray) -> np.ndarray:
    q = (img_bgr.astype(np.int32) * BINS) >> 8
    return (q[..., 0] * BINS + q[..., 1]) * BINS + q[..., 2]


def _histogram(idx: np.ndarray, where: np.ndarray) -> np.ndarray:
    h = np.bincount(idx[where], minlength=BINS ** 3).astype(np.float64)
    return h / max(h.sum(), 1.0)


def _likeness(a: np.ndarray | None, b: np.ndarray) -> float:
    """Bhattacharyya coefficient: 1 = same colors, 0 = nothing in common."""
    return 0.0 if a is None else float(np.sqrt(a * b).sum())


@dataclass
class PersonTracker:
    """Follows the chosen people from frame to frame (see the module docstring).

    Call :meth:`select` with points; on the next :meth:`update` each point is
    resolved to the person blob under it. ``update`` returns, for every pixel,
    whether it belongs to the chosen people's blobs (soft only at the edges),
    or ``None`` while nobody has been chosen (meaning: apply to everyone).
    """

    work_width: int = 320
    pending_frames: int = 15
    """How many frames to keep trying to resolve a selected point before giving up."""

    pending: list[Point] = field(default_factory=list)
    failed_points: list[Point] = field(default_factory=list)
    """Points that never landed on a person (for warnings)."""
    labels: np.ndarray | None = None
    """Work-res blob labels: 0 nobody, CHOSEN, OTHER or BOTH (merged)."""
    looks: list = field(default_factory=lambda: [None, None])
    """Color histograms of the chosen side and of everyone else."""
    _gray: np.ndarray | None = None
    _area: float = 0.0
    """Typical blob size of the chosen person (work-res pixels)."""
    _pending_age: int = 0
    _replace: bool = True
    _nobody: bool = False
    _dis: cv2.DISOpticalFlow = field(default_factory=lambda: cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM))

    @property
    def active(self) -> bool:
        return self.labels is not None or self._nobody

    @property
    def visible(self) -> bool:
        """Whether the chosen people are in the current frame."""
        return self.labels is not None and bool(np.any((self.labels == CHOSEN) | (self.labels == BOTH)))

    @property
    def merged(self) -> bool:
        """Whether the chosen person is currently touching someone else."""
        return self.labels is not None and bool(np.any(self.labels == BOTH))

    def select(self, points: Sequence[Point], add: bool = False) -> None:
        """Choose the people at ``points`` (pixel coords). Replaces the current
        choice unless ``add``; takes effect on the next update."""
        self.pending = list(points)
        self._pending_age = 0
        self._replace = not add
        # If nobody had the effect, nobody keeps it until a point lands on someone.

    def select_nobody(self) -> None:
        """Nobody gets the effect: every person is background."""
        self.clear()
        self._nobody = True

    def clear(self) -> None:
        """Back to everyone."""
        self.labels = None
        self.pending = []
        self.looks = [None, None]
        self._area = 0.0
        self._nobody = False

    def forget_regions(self) -> None:
        """Drop the tracked labels (e.g. the frame size changed) but keep a
        selection that hasn't been resolved yet."""
        self.labels = None
        self._gray = None

    def update(self, frame_bgr: np.ndarray, everyone: np.ndarray) -> np.ndarray | None:
        """Advance one frame. ``everyone`` is the segmenter's mask of all people."""
        h, w = frame_bgr.shape[:2]
        if self._nobody and not self.pending:
            return np.zeros((h, w), np.float32)
        ws = _work_size(w, h, self.work_width)
        small = cv2.resize(frame_bgr, ws, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        n, blobs = person_blobs(_shrink(everyone, ws))
        idx = _color_index(small)

        labels = self._assign(gray, blobs, n, idx) if self.labels is not None else None
        if self.pending:
            labels = self._resolve_pending(labels, blobs, n, ws[0] / w)
        if labels is not None:
            self._learn(labels, blobs, n, idx)
            self.labels = labels
        self._gray = gray
        if self._nobody:
            return np.zeros((h, w), np.float32)
        if self.labels is None:
            return None
        chosen = ((self.labels == CHOSEN) | (self.labels == BOTH)).astype(np.float32)
        return to_full(chosen, blobs > 0, (w, h))

    # ------------------------------------------------------------------ steps
    def _carry(self, gray: np.ndarray) -> list[np.ndarray]:
        """Last frame's CHOSEN / OTHER / BOTH masks, moved into this frame."""
        masks = [(self.labels == c).astype(np.float32) for c in (CHOSEN, OTHER, BOTH)]
        if self._gray is None or self._gray.shape != gray.shape:
            return masks
        flow = self._dis.calc(gray, self._gray, None)  # where each pixel was last frame
        hh, ww = gray.shape
        xs, ys = np.meshgrid(np.arange(ww, dtype=np.float32), np.arange(hh, dtype=np.float32))
        mx, my = xs + flow[..., 0], ys + flow[..., 1]
        return [cv2.remap(m, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) for m in masks]

    def _assign(self, gray: np.ndarray, blobs: np.ndarray, n: int, idx: np.ndarray) -> np.ndarray:
        mc, mo, mb = self._carry(gray)
        out = np.zeros(blobs.shape, np.uint8)
        size = max(self._area, 1.0)
        # (blob, area, chosen / other / merged label mass that landed on it, in pixels)
        info = []
        for k in range(1, n):
            blob = blobs == k
            area = np.count_nonzero(blob)
            if area:
                info.append((blob, area, float(mc[blob].sum()), float(mo[blob].sum()), float(mb[blob].sum())))
        big = lambda area: area >= 0.25 * size  # noqa: E731  (person-sized, not a hand or a speck)
        had_merged = bool(np.any(self.labels == BOTH))

        # A merged pair separating: two or more person-sized pieces take over
        # the merged label (or one does and a new person-sized piece appears
        # next to it where the flow lost track).
        heirs = [i for i in info if big(i[1]) and i[4] > 0.1 * i[1]]
        if had_merged and heirs:
            heirs += [i for i in info if big(i[1]) and i[2] + i[3] + i[4] < 0.2 * i[1]]
        splitting = len(heirs) > 1

        for blob, area, c, o, b in info:
            if splitting and any(blob is h[0] for h in heirs):
                continue  # decided below
            # A label counts if it covers a good part of this blob (a head that
            # split off) or a good part of that person (them mostly hidden
            # behind someone else in a bigger blob).
            has_c = c > 0.15 * area or c > 0.3 * size
            has_o = o > 0.15 * area or o > 0.3 * size
            if b > 0.3 * area and not splitting:
                has_c = has_o = True
            out[blob] = BOTH if has_c and has_o else (CHOSEN if has_c else OTHER)

        if splitting:  # which piece is the chosen person? the one that looks like them
            scores = [self._resemblance(idx, blob) + 0.5 * (c - o) / area for blob, area, c, o, _ in heirs]
            best = int(np.argmax(scores))
            for j, (blob, *_rest) in enumerate(heirs):
                out[blob] = CHOSEN if j == best else OTHER

        if not np.any((out == CHOSEN) | (out == BOTH)) and self.looks[0] is not None:
            # Lost them (hidden, out of frame, or a wrong call above): any
            # person-sized blob with their colors gets them back.
            cands = [(self._resemblance(idx, blob), blob) for blob, area, *_ in info if big(area)]
            if cands:
                score, blob = max(cands, key=lambda t: t[0])
                lc = _likeness(self.looks[0], _histogram(idx, blob))
                if lc > 0.55 and score > 0.05:
                    out[blob] = CHOSEN
        return out

    def _resemblance(self, idx: np.ndarray, blob: np.ndarray) -> float:
        """How much more a blob looks like the chosen person than like everyone else."""
        hist = _histogram(idx, blob)
        return _likeness(self.looks[0], hist) - _likeness(self.looks[1], hist)

    def _resolve_pending(self, labels: np.ndarray | None, blobs: np.ndarray, n: int, s: float) -> np.ndarray | None:
        self._pending_age += 1
        reach = 0.03 * blobs.shape[1]
        picked = set()
        unresolved = []
        for x, y in self.pending:
            k = blob_at(blobs, x * s, y * s, reach)
            if k is None:
                unresolved.append((x, y))
            else:
                picked.add(k)
        if picked:
            self._nobody = False
            if self._replace or labels is None:
                labels = np.where(blobs > 0, OTHER, 0).astype(np.uint8)
                self.looks = [None, None]
                self._area = 0.0
                self._replace = False  # points resolved later add to this choice
            for k in picked:
                labels[blobs == k] = CHOSEN
        self.pending = unresolved
        if self.pending and self._pending_age >= self.pending_frames:
            self.failed_points += self.pending
            self.pending = []
        return labels

    def _learn(self, labels: np.ndarray, blobs: np.ndarray, n: int, idx: np.ndarray) -> None:
        """Update the color histograms, only from blobs that are one side alone."""
        mine = labels == CHOSEN
        area = float(np.count_nonzero(mine))
        if area:
            self._area = area if self._area == 0 else 0.9 * self._area + 0.1 * area
            self._blend(0, _histogram(idx, mine))
        rest = np.zeros_like(mine)
        for k in range(1, n):
            blob = blobs == k
            if np.count_nonzero(blob) >= 0.3 * self._area and labels[blob].max() == OTHER:
                rest |= blob  # skip specks: a stray bit of wall isn't "everyone else"
        if rest.any():
            self._blend(1, _histogram(idx, rest))

    def _blend(self, side: int, hist: np.ndarray) -> None:
        self.looks[side] = hist if self.looks[side] is None else 0.92 * self.looks[side] + 0.08 * hist

@dataclass
class Selection:
    """Who gets the effect in a recorded video: the people at ``points``
    (normalized 0-1 image coords) at time ``time`` seconds. No points means
    nobody: every person is treated as background for the whole video."""

    points: list[Point]
    time: float = 0.0

    def pixels(self, w: int, h: int) -> list[Point]:
        return [(x * w, y * h) for x, y in self.points]

    def as_args(self) -> str:
        """The command-line flags that reproduce this selection."""
        if not self.points:
            return "--nobody"
        targets = " ".join(f"--target {x:.4f},{y:.4f}" for x, y in self.points)
        return f"{targets} --select-at {self.time:.3f}"


def parse_point(text: str) -> Point:
    """Parse 'X,Y' with X and Y as fractions of the frame width/height."""
    try:
        x, y = (float(v) for v in text.split(","))
    except ValueError:
        raise ValueError(f"invalid point {text!r}; use X,Y as fractions of the frame, e.g. 0.42,0.6") from None
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        raise ValueError(f"point {text!r} must be fractions of the frame between 0 and 1, e.g. 0.42,0.6")
    return x, y
