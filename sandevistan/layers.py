"""The shared clip format: a cut-out layer plus a homography per frame.

This is the one interface every part of the project (matting, registration,
look, clones, evaluation) agrees on, so pieces written by different people plug
together. A clip is a directory:

    clip/
      meta.json              fps, width, height, n_frames, frame_ext, canvas info
      frames/000000.jpg      RGB frames
      alpha_<kind>/000000.png  one matte set per method, 8-bit:
                               alpha_bgsub, alpha_rvm, alpha_mediapipe,
                               alpha_matanyone (imported), alpha_gt (ground truth / hand labels)
      homographies.npy       (N, 3, 3) float64, frame -> canvas. Missing = static camera (identity).
      homographies_gt.npy    optional ground truth (synthetic clips)
      plate.png              clean plate (empty background), static camera
      mosaic.png             panorama background, moving camera

Heavy models run once and their mattes are cached here; compositing is cheap
and can be re-run as often as the look changes.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from . import io

# Which matte to use when the caller says "auto": best quality first.
ALPHA_PRIORITY = ["matanyone", "rvm", "mediapipe", "bgsub", "gt"]


class Clip:
    def __init__(self, root):
        self.root = Path(root)
        meta_path = self.root / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"{self.root} is not a clip directory (no meta.json)")
        self.meta = json.loads(meta_path.read_text())

    # ------------------------------------------------------------ creation
    @classmethod
    def create(cls, root, fps: float, width: int, height: int, frame_ext: str = "jpg") -> "Clip":
        root = Path(root)
        (root / "frames").mkdir(parents=True, exist_ok=True)
        meta = {"fps": float(fps), "width": int(width), "height": int(height),
                "n_frames": 0, "frame_ext": frame_ext}
        (root / "meta.json").write_text(json.dumps(meta, indent=2))
        return cls(root)

    @classmethod
    def from_video(cls, video, root, max_dim: int = 1280, start: int = 0, end=None, step: int = 1) -> "Clip":
        """Extract frames of a video into a new clip directory, downscaled so the
        longer side is at most `max_dim` pixels."""
        reader = io.VideoReader(video)
        clip = None
        for i, frame in enumerate(reader):
            if i < start or (i - start) % step:
                continue
            if end is not None and i >= end:
                break
            s = min(1.0, max_dim / max(frame.shape[:2]))
            if s < 1.0:
                frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if clip is None:
                clip = cls.create(root, reader.fps / step, frame.shape[1], frame.shape[0])
                clip.meta["source"] = str(video)
            clip.write_frame(clip.n, frame)
        reader.close()
        if clip is None:
            raise IOError(f"no frames read from {video}")
        clip.save_meta()
        return clip

    def save_meta(self):
        (self.root / "meta.json").write_text(json.dumps(self.meta, indent=2))

    # ---------------------------------------------------------- properties
    @property
    def n(self) -> int:
        return self.meta["n_frames"]

    @property
    def fps(self) -> float:
        return self.meta["fps"]

    @property
    def size(self):
        """(width, height)"""
        return self.meta["width"], self.meta["height"]

    # -------------------------------------------------------------- frames
    def frame_path(self, i: int) -> Path:
        return self.root / "frames" / f"{i:06d}.{self.meta['frame_ext']}"

    def read_frame(self, i: int) -> np.ndarray:
        return io.read_image(self.frame_path(i))

    def write_frame(self, i: int, rgb: np.ndarray):
        path = self.frame_path(i)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        params = [cv2.IMWRITE_JPEG_QUALITY, 95] if path.suffix == ".jpg" else []
        cv2.imwrite(str(path), bgr, params)
        self.meta["n_frames"] = max(self.meta["n_frames"], i + 1)

    def read_gray(self, i: int) -> np.ndarray:
        return cv2.imread(str(self.frame_path(i)), cv2.IMREAD_GRAYSCALE)

    # --------------------------------------------------------------- mattes
    def alpha_path(self, i: int, kind: str) -> Path:
        return self.root / f"alpha_{kind}" / f"{i:06d}.png"

    def alpha_kinds(self) -> list:
        return sorted(p.name[len("alpha_"):] for p in self.root.glob("alpha_*") if p.is_dir())

    def pick_alpha(self, kind: str = "auto"):
        """Resolve "auto" to the best matte set present; None if there is none."""
        kinds = self.alpha_kinds()
        if kind != "auto":
            if kind not in kinds:
                raise FileNotFoundError(f"{self.root} has no alpha_{kind}/ (available: {kinds})")
            return kind
        return next((k for k in ALPHA_PRIORITY if k in kinds), kinds[0] if kinds else None)

    def has_alpha(self, i: int, kind: str) -> bool:
        return self.alpha_path(i, kind).exists()

    def read_alpha(self, i: int, kind: str) -> np.ndarray:
        a = cv2.imread(str(self.alpha_path(i, kind)), cv2.IMREAD_GRAYSCALE)
        if a is None:
            raise FileNotFoundError(self.alpha_path(i, kind))
        return a.astype(np.float32) / 255.0

    def write_alpha(self, i: int, alpha: np.ndarray, kind: str):
        path = self.alpha_path(i, kind)
        path.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(path), (np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8))

    # --------------------------------------------------------- homographies
    def homographies(self, name: str = "homographies") -> np.ndarray:
        """(N, 3, 3) frame -> canvas. Identity when the file is missing (static camera)."""
        path = self.root / f"{name}.npy"
        if path.exists():
            return np.load(path)
        return np.tile(np.eye(3), (self.n, 1, 1))

    def has_homographies(self, name: str = "homographies") -> bool:
        return (self.root / f"{name}.npy").exists()

    def set_homographies(self, Hs: np.ndarray, name: str = "homographies"):
        np.save(self.root / f"{name}.npy", np.asarray(Hs, np.float64))

    # ----------------------------------------------------- plate and mosaic
    def read_plate(self):
        path = self.root / "plate.png"
        return io.read_image(path) if path.exists() else None

    def write_plate(self, rgb: np.ndarray):
        io.write_image(self.root / "plate.png", rgb)

    def read_mosaic(self):
        """Returns (mosaic RGB, T) where T maps canvas -> mosaic pixels, or (None, None)."""
        path = self.root / "mosaic.png"
        if not path.exists() or "canvas_T" not in self.meta:
            return None, None
        return io.read_image(path), np.array(self.meta["canvas_T"], np.float64)

    def write_mosaic(self, rgb: np.ndarray, T: np.ndarray):
        io.write_image(self.root / "mosaic.png", rgb)
        self.meta["canvas_T"] = np.asarray(T).tolist()
        self.save_meta()
