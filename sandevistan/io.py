"""Image and video input/output. Everything crossing this boundary is RGB uint8."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np


def read_image(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def write_image(path, img: np.ndarray) -> None:
    """Write an RGB (H, W, 3) or gray (H, W) uint8 image."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    if not cv2.imwrite(str(path), img):
        raise IOError(f"could not write {path}")


class VideoReader:
    """Iterate RGB frames of a video file (or a camera index)."""

    def __init__(self, source):
        self.cap = cv2.VideoCapture(source if isinstance(source, int) else str(source))
        if not self.cap.isOpened():
            raise IOError(f"could not open video source {source!r}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def read(self):
        ok, frame = self.cap.read()
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB) if ok else None

    def __iter__(self):
        while (frame := self.read()) is not None:
            yield frame

    def close(self):
        self.cap.release()


class VideoWriter:
    """Write RGB frames to an H.264 .mp4 that plays everywhere.

    Pipes raw frames to ffmpeg when it is installed (QuickTime/browser-friendly
    yuv420p); otherwise falls back to OpenCV's mp4v encoder.
    """

    def __init__(self, path, fps: float = 30.0, crf: int = 18):
        self.path, self.fps, self.crf = str(path), float(fps), crf
        self._proc = self._cv = None
        Path(path).parent.mkdir(parents=True, exist_ok=True)

    def _open(self, w: int, h: int):
        if shutil.which("ffmpeg"):
            cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{w}x{h}", "-r", f"{self.fps:g}", "-i", "-", "-an",
                   "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",          # H.264 needs even dimensions
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(self.crf), self.path]
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self._cv = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (w, h))

    def write(self, rgb: np.ndarray):
        if self._proc is None and self._cv is None:
            self._open(rgb.shape[1], rgb.shape[0])
        if self._proc is not None:
            self._proc.stdin.write(np.ascontiguousarray(rgb).tobytes())
        else:
            self._cv.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    def close(self):
        if self._proc is not None:
            self._proc.stdin.close()
            self._proc.wait()
        if self._cv is not None:
            self._cv.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def label(img: np.ndarray, text: str) -> np.ndarray:
    """Return a copy of `img` with a caption in the top-left corner (for figures)."""
    out = img.copy()
    s = max(0.45, img.shape[0] / 720.0)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, s, 2)
    cv2.rectangle(out, (0, 0), (tw + 16, th + 18), (0, 0, 0), -1)
    cv2.putText(out, text, (8, th + 8), cv2.FONT_HERSHEY_SIMPLEX, s, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def grid(images: list, cols: int) -> np.ndarray:
    """Tile same-size images into a contact sheet, row-major."""
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    sheet = np.zeros((rows * h, cols * w, 3), np.uint8)
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        sheet[r * h:(r + 1) * h, c * w:(c + 1) * w] = img
    return sheet
