"""Interactive picker: click the person (or people) in a video who should get the effect."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

from .people import Selection, _shrink, _work_size, anchor_point, blob_at, person_blobs, to_full
from .segmentation import Segmenter
from .video import resize_to_width

WINDOW = "Sandevistan - pick who gets the effect"
HELP = "click: choose/unchoose   , .: step frame   ENTER: done   ESC: cancel"
COLORS = [(255, 170, 40), (60, 200, 255), (255, 80, 200), (80, 255, 120), (90, 90, 255), (255, 255, 90)]


class PickerCancelled(Exception):
    pass


def _text(img, s, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


class PeoplePicker:
    """State behind the picker window (kept free of GUI calls so it can be tested).

    Every separate blob of the segmentation mask is one choice. People who
    touch each other form a single blob, so pick a frame where they're apart.
    """

    def __init__(self, video_path: str | Path, segmenter: Segmenter,
                 max_width: int | None = None, start_time: float = 0.0):
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            raise FileNotFoundError(f"could not open video {video_path}")
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps and 1 <= fps <= 240 else 30.0
        self.total = max(1, int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1)
        self.segmenter = segmenter
        self._blobs: np.ndarray | None = None
        self.max_width = max_width
        self.index = -1
        self.frame: np.ndarray | None = None
        self.cutouts: list[np.ndarray] = []
        self.selected: set[int] = set()
        self.hover: int | None = None
        self.load(min(self.total - 1, max(0, int(round(start_time * self.fps)))))

    def close(self) -> None:
        self.cap.release()

    @property
    def time(self) -> float:
        return self.index / self.fps

    def load(self, index: int) -> None:
        index = int(np.clip(index, 0, self.total - 1))
        if index == self.index:
            return
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = self.cap.read()
        if not ok:
            if self.frame is None:
                raise RuntimeError("could not read a frame from the video")
            return
        self.index = index
        self.frame = resize_to_width(frame, self.max_width)
        h, w = self.frame.shape[:2]
        ts = int(round(self.time * 1000))
        everyone = self.segmenter(self.frame, ts)
        n, self._blobs = person_blobs(_shrink(everyone, _work_size(w, h, 320)))
        people = self._blobs > 0
        self._ids = [k for k in range(1, n) if np.any(self._blobs == k)]
        self.cutouts = [everyone * to_full((self._blobs == k).astype(np.float32), people, (w, h)) for k in self._ids]
        self.selected = set()
        self.hover = None

    def person_at(self, x: float, y: float) -> int | None:
        if self._blobs is None or self.frame is None:
            return None
        s = self._blobs.shape[1] / self.frame.shape[1]
        k = blob_at(self._blobs, x * s, y * s, 0.03 * self._blobs.shape[1])
        return self._ids.index(k) if k in self._ids else None

    def click(self, x: float, y: float) -> None:
        i = self.person_at(x, y)
        if i is not None:
            self.selected ^= {i}

    def selection(self) -> Selection:
        """The chosen people (no points = nobody gets the effect)."""
        if not self.selected or self.frame is None:
            return Selection([], self.time)
        h, w = self.frame.shape[:2]
        pts = []
        for i in sorted(self.selected):
            x, y = anchor_point(self.cutouts[i])
            pts.append(((x + 0.5) / w, (y + 0.5) / h))
        return Selection(pts, self.time)

    def render(self) -> np.ndarray:
        assert self.frame is not None
        f = self.frame.astype(np.float32)
        out = f * 0.45
        for i, cut in enumerate(self.cutouts):
            col = np.array(COLORS[i % len(COLORS)], np.float32)
            m = cut[..., None]
            if i in self.selected:
                out = out * (1 - m) + f * m  # chosen people at full brightness
            else:
                a = 0.55 if i == self.hover else 0.35
                out = out * (1 - m * a) + (f * 0.6 + col * 0.4) * (m * a)
        out = np.clip(out, 0, 255).astype(np.uint8)
        for i, cut in enumerate(self.cutouts):
            col = COLORS[i % len(COLORS)]
            contours, _ = cv2.findContours((cut > 0.5).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            thick = 3 if i in self.selected else (2 if i == self.hover else 1)
            cv2.drawContours(out, contours, -1, col, thick, cv2.LINE_AA)
            x, y = anchor_point(cut)
            label = f"{i + 1}" + (" EFFECT" if i in self.selected else "")
            _text(out, label, (int(x) - 8, int(y)), 0.8, col, 2)

        n = len(self.selected)
        who = "nobody (all background)" if n == 0 else f"{n} person{'s' if n > 1 else ''} chosen"
        status = (f"frame {self.index + 1}/{self.total}  t={self.time:.2f}s   "
                  f"people found: {len(self.cutouts)}   effect on: {who}")
        _text(out, "Click the person(s) who should get the effect", (16, 30), 0.7, (120, 255, 120), 2)
        _text(out, status, (16, 58), 0.5)
        if not self.cutouts:
            _text(out, "No people found in this frame - try another one with , and .", (16, 86), 0.55, (90, 90, 255))
        else:
            _text(out, "People touching each other show up as one shape: pick a frame where they're apart.",
                  (16, 86), 0.5, (200, 200, 200))
        _text(out, HELP, (16, out.shape[0] - 14), 0.45, (220, 220, 220))
        return out


def pick_people(video_path: str | Path, segmenter: Segmenter,
                max_width: int | None = None, start_time: float = 0.0) -> Selection:
    """Show the picker window. Returns the selection (no points = nobody), or
    raises :class:`PickerCancelled` if the window is closed with ESC."""
    picker = PeoplePicker(video_path, segmenter, max_width, start_time)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    h, w = picker.frame.shape[:2]
    scale = min(1.0, 1400 / w, 900 / h)
    cv2.resizeWindow(WINDOW, int(w * scale), int(h * scale))
    want = {"index": picker.index}

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_MOUSEMOVE:
            picker.hover = picker.person_at(x, y)
        elif event == cv2.EVENT_LBUTTONDOWN:
            picker.click(x, y)

    def on_trackbar(pos):
        want["index"] = pos

    cv2.setMouseCallback(WINDOW, on_mouse)
    cv2.createTrackbar("frame", WINDOW, picker.index, picker.total - 1, on_trackbar)
    try:
        while True:
            if want["index"] != picker.index:
                picker.load(want["index"])
            cv2.imshow(WINDOW, picker.render())
            key = cv2.waitKey(30) & 0xFF
            if key in (13, 10):
                return picker.selection()
            if key in (27, ord("q")):
                raise PickerCancelled()
            if key in (ord(","), ord(".")):
                want["index"] = int(np.clip(picker.index + (1 if key == ord(".") else -1), 0, picker.total - 1))
                cv2.setTrackbarPos("frame", WINDOW, want["index"])
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                raise PickerCancelled()
    finally:
        picker.close()
        cv2.destroyWindow(WINDOW)
        cv2.waitKey(1)


def print_selection(sel: Selection) -> None:
    if not sel.points:
        print("Nobody chosen: every person is treated as background. To skip the picker next time,"
              " use:\n  --nobody", file=sys.stderr)
    else:
        print(f"Chosen at {sel.time:.2f}s. To skip the picker next time, use:\n  {sel.as_args()}", file=sys.stderr)
