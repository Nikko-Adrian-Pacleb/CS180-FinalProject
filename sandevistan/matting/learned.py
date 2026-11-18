"""Off-the-shelf learned matting. NOT our contribution: cite these in every write-up.

  RVM        Lin et al., "Robust High-Resolution Video Matting with Temporal
             Guidance", WACV 2022. https://github.com/PeterL1n/RobustVideoMatting
             Needs: pip install torch torchvision   (weights download on first use)
  MediaPipe  Google's Image Segmenter task (CPU, soft edges on full bodies).
             Needs: pip install mediapipe, plus a .tflite model file, e.g.
             selfie_segmenter.tflite from the MediaPipe Image Segmenter docs,
             saved as models/selfie_segmenter.tflite.

For the best offline mattes (SAM 2/3 + MatAnyone on Colab), run those tools
outside this repo and import the result: `sandevistan import-alpha`.

STATUS: see docs/HANDOFF.md for which of these wrappers have been run end to end.
"""
from __future__ import annotations

import os

import numpy as np


class RVMMatter:
    """Robust Video Matting. Recurrent: call on consecutive frames, `reset()` between clips."""

    name = "rvm"

    def __init__(self, variant: str = "mobilenetv3", device: str | None = None, downsample_ratio: float | None = None):
        import torch
        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.device = device
        self.model = torch.hub.load("PeterL1n/RobustVideoMatting", variant, trust_repo=True).eval().to(device)
        self.ratio = downsample_ratio
        self.reset()

    def reset(self):
        self.rec = [None] * 4

    def __call__(self, rgb_u8: np.ndarray) -> np.ndarray:
        torch = self.torch
        h, w = rgb_u8.shape[:2]
        src = torch.from_numpy(np.ascontiguousarray(rgb_u8)).to(self.device).permute(2, 0, 1).float().div(255)[None]
        ratio = self.ratio or min(512.0 / max(h, w), 1.0)     # the authors' recommendation: ~512 px internally
        with torch.no_grad():
            _fgr, pha, *self.rec = self.model(src, *self.rec, ratio)
        return pha[0, 0].clamp(0, 1).float().cpu().numpy()


class MediaPipeMatter:
    """MediaPipe Image Segmenter (per-frame, no temporal memory)."""

    name = "mediapipe"

    def __init__(self, model_path: str | None = None):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        self.mp = mp
        model_path = model_path or os.environ.get("SANDEVISTAN_MP_MODEL", "models/selfie_segmenter.tflite")
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"MediaPipe model not found at {model_path}. Download a segmentation .tflite from "
                "https://ai.google.dev/mediapipe/solutions/vision/image_segmenter and put it there, "
                "or set SANDEVISTAN_MP_MODEL.")
        options = vision.ImageSegmenterOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE, output_confidence_masks=True, output_category_mask=False)
        self.segmenter = vision.ImageSegmenter.create_from_options(options)

    def reset(self):
        pass

    def __call__(self, rgb_u8: np.ndarray) -> np.ndarray:
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb_u8))
        masks = self.segmenter.segment(image).confidence_masks
        if len(masks) == 1:                       # binary model: the single mask is "person"
            return np.asarray(masks[0].numpy_view(), np.float32).copy()
        # multi-class model: category 0 is background, everything else is the person
        return 1.0 - np.asarray(masks[0].numpy_view(), np.float32)
