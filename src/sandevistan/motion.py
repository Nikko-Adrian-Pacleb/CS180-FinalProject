"""Camera motion from optical flow, used to keep the trail locked to the world.

Each frame we estimate how the *background* moved since the previous frame
(the person is masked out so their motion doesn't pollute the estimate):

* ``homography``: sparse Lucas-Kanade tracks on background corners, with a
  forward/backward consistency check, fitted with RANSAC to a full 3x3
  perspective transform. Correct for camera pan/tilt/roll/zoom and for planar
  scenes, and very stable.
* ``dense``: the homography plus a smoothed residual from dense DIS optical
  flow, so regions at different depths can move differently (parallax).

The trail buffer is warped by this motion every frame, so afterimages stay
where they were laid down in the scene and share its perspective as the
camera moves. Separately we compute the person's own residual flow
(background-aligned previous frame -> current frame), which the trail uses to
synthesize in-between afterimages during fast movement.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class MotionEstimate:
    size: tuple[int, int]
    """(width, height) of the full-resolution frame."""
    H: np.ndarray = field(default_factory=lambda: np.eye(3))
    """Maps previous-frame pixel coords to current-frame coords."""
    backward_map: tuple[np.ndarray, np.ndarray] | None = None
    """Dense mode: for each current pixel, its source location in the previous frame."""
    person_flow: np.ndarray | None = None
    """Person's own motion (prev aligned -> cur), HxWx2 at ``person_flow_scale``."""
    person_flow_scale: float = 1.0
    inliers: int = 0
    tracks: tuple[np.ndarray, np.ndarray] | None = None
    """Inlier (prev, cur) point pairs at full resolution, for the debug view."""

    @property
    def is_identity(self) -> bool:
        return self.backward_map is None and np.allclose(self.H, np.eye(3), atol=1e-6)

    def warp(self, img: np.ndarray) -> np.ndarray:
        """Carry an image laid out in previous-frame coordinates into the current frame."""
        if self.is_identity:
            return img
        if self.backward_map is not None:
            mx, my = self.backward_map
            return cv2.remap(img, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return cv2.warpPerspective(
            img, self.H, self.size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )


def _S(s: float) -> np.ndarray:
    """Full-res -> scaled pixel coords, matching cv2.resize's pixel-center convention."""
    o = 0.5 * s - 0.5
    return np.array([[s, 0.0, o], [0.0, s, o], [0.0, 0.0, 1.0]])


def _scale_h(H: np.ndarray, s: float) -> np.ndarray:
    """Convert a homography estimated at scale ``s`` to full resolution."""
    return np.linalg.inv(_S(s)) @ H @ _S(s)


def _plausible(H: np.ndarray | None, w: int, h: int) -> bool:
    if H is None or not np.all(np.isfinite(H)) or abs(H[2, 2]) < 1e-8:
        return False
    corners = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32).reshape(-1, 1, 2)
    warped = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    if not cv2.isContourConvex(warped.astype(np.float32)):
        return False
    area = cv2.contourArea(warped.astype(np.float32)) / float(w * h)
    if not 0.6 < area < 1.6:
        return False
    # A single frame of camera motion never moves a corner by half the frame.
    return float(np.abs(warped - corners.reshape(-1, 2)).max()) < 0.5 * max(w, h)


class CameraMotionEstimator:
    def __init__(self, mode: str = "homography", feature_width: int = 640, flow_width: int = 320):
        if mode not in ("homography", "dense", "none"):
            raise ValueError(f"unknown motion mode {mode!r}")
        self.mode = mode
        self.feature_width = feature_width
        self.flow_width = flow_width
        self._dis_bg = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self._dis_person = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self.reset()

    def reset(self) -> None:
        self._prev_feat: np.ndarray | None = None
        self._prev_flow: np.ndarray | None = None
        self._prev_excl: np.ndarray | None = None
        self._size: tuple[int, int] | None = None
        self.last: MotionEstimate | None = None

    @staticmethod
    def _resize(img: np.ndarray, s: float, interp=cv2.INTER_AREA) -> np.ndarray:
        if s == 1.0:
            return img
        h, w = img.shape[:2]
        return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=interp)

    def _exclusion(self, person_mask: np.ndarray, s: float) -> np.ndarray:
        """Binary mask (uint8 0/255) of where the person is, generously grown."""
        small = self._resize(person_mask, s)
        r = max(3, int(round(0.025 * small.shape[1])))
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (2 * r + 1, 2 * r + 1))  # separable: fast
        return cv2.dilate((small > 0.15).astype(np.uint8) * 255, k)

    def estimate(self, frame_bgr: np.ndarray, person_mask: np.ndarray, want_person_flow: bool = False) -> MotionEstimate:
        h, w = frame_bgr.shape[:2]
        size = (w, h)
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        sf = min(1.0, self.feature_width / w)
        sd = min(1.0, self.flow_width / w)
        feat = self._resize(gray, sf)
        flow_img = self._resize(gray, sd)
        excl = self._exclusion(person_mask, sf)

        est = MotionEstimate(size=size)
        if self._prev_feat is not None and self._size == size:
            if self.mode != "none":
                est = self._estimate_camera(feat, excl, sf, size)
                if self.mode == "dense":
                    self._add_dense_residual(est, flow_img, person_mask, sd)
            if want_person_flow:
                self._person_flow(est, flow_img, sd)

        self._prev_feat, self._prev_flow, self._prev_excl, self._size = feat, flow_img, excl, size
        self.last = est
        return est

    def _estimate_camera(self, feat: np.ndarray, excl: np.ndarray, sf: float, size: tuple[int, int]) -> MotionEstimate:
        est = MotionEstimate(size=size)
        fh, fw = feat.shape
        bg_prev = cv2.bitwise_not(self._prev_excl)
        p0 = cv2.goodFeaturesToTrack(
            self._prev_feat, maxCorners=600, qualityLevel=0.005, minDistance=max(4, fw // 90),
            mask=bg_prev, blockSize=7,
        )
        if p0 is None or len(p0) < 8:
            return est
        lk = dict(winSize=(17, 17), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.02))
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(self._prev_feat, feat, p0, None, **lk)
        p0r, st2, _ = cv2.calcOpticalFlowPyrLK(feat, self._prev_feat, p1, None, **lk)
        fb = np.linalg.norm((p0 - p0r).reshape(-1, 2), axis=1)
        good = (st1.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
        q1 = p1.reshape(-1, 2)
        inside = (q1[:, 0] >= 0) & (q1[:, 0] < fw) & (q1[:, 1] >= 0) & (q1[:, 1] < fh)
        good &= inside
        xi = np.clip(q1[:, 0].astype(int), 0, fw - 1)
        yi = np.clip(q1[:, 1].astype(int), 0, fh - 1)
        good &= excl[yi, xi] == 0  # landed on background in the current frame too
        a, b = p0.reshape(-1, 2)[good], q1[good]
        if len(a) < 10:
            return est

        Hs, inl = cv2.findHomography(a, b, cv2.RANSAC, 1.5, maxIters=2000, confidence=0.995)
        n_in = int(inl.sum()) if inl is not None else 0
        if not _plausible(Hs, fw, fh) or n_in < 10:
            # Too few/degenerate points for perspective: fall back to similarity.
            A, inl = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=1.5)
            if A is None:
                return est
            Hs = np.vstack([A, [0.0, 0.0, 1.0]])
            n_in = int(inl.sum()) if inl is not None else 0
            if not _plausible(Hs, fw, fh):
                return est
        est.H = _scale_h(Hs, sf)
        est.inliers = n_in
        mask = inl.ravel().astype(bool) if inl is not None else np.ones(len(a), bool)
        est.tracks = (a[mask] / sf, b[mask] / sf)
        return est

    def _add_dense_residual(self, est: MotionEstimate, cur: np.ndarray, person_mask: np.ndarray, sd: float) -> None:
        """Dense mode: homography + smoothed background flow residual (parallax)."""
        fh, fw = cur.shape
        flow_b = self._dis_bg.calc(cur, self._prev_flow, None)  # cur -> prev, flow-res pixels
        Hf_inv = np.linalg.inv(_S(sd) @ est.H @ np.linalg.inv(_S(sd))).astype(np.float32)
        xs, ys = np.meshgrid(np.arange(fw, dtype=np.float32), np.arange(fh, dtype=np.float32))
        den = Hf_inv[2, 0] * xs + Hf_inv[2, 1] * ys + Hf_inv[2, 2]
        hx = (Hf_inv[0, 0] * xs + Hf_inv[0, 1] * ys + Hf_inv[0, 2]) / den
        hy = (Hf_inv[1, 0] * xs + Hf_inv[1, 1] * ys + Hf_inv[1, 2]) / den
        resid = flow_b - np.dstack([hx - xs, hy - ys])

        # Trust only background pixels, then fill the person region from its
        # surroundings via normalized convolution and smooth out noise.
        wgt = 1.0 - (self._exclusion(person_mask, sd) > 0).astype(np.float32)
        mag = np.linalg.norm(resid, axis=2)
        wgt *= (mag < 0.08 * fw).astype(np.float32)  # reject wild vectors
        sigma = max(2.0, fw / 40.0)
        num = cv2.GaussianBlur(resid * wgt[..., None], (0, 0), sigma)
        den_w = cv2.GaussianBlur(wgt, (0, 0), sigma)[..., None]
        resid_s = np.where(den_w > 1e-3, num / np.maximum(den_w, 1e-3), 0.0).astype(np.float32)

        w, h = est.size
        mx = cv2.resize((hx + resid_s[..., 0]) / sd, (w, h), interpolation=cv2.INTER_LINEAR)
        my = cv2.resize((hy + resid_s[..., 1]) / sd, (w, h), interpolation=cv2.INTER_LINEAR)
        # Convert flow-res source coords back to full-res (inverse of _S).
        off = 0.5 / sd - 0.5
        est.backward_map = ((mx + off).astype(np.float32), (my + off).astype(np.float32))

    def _person_flow(self, est: MotionEstimate, cur: np.ndarray, sd: float) -> None:
        fh, fw = cur.shape
        Hf = _S(sd) @ est.H @ np.linalg.inv(_S(sd))
        aligned = cv2.warpPerspective(self._prev_flow, Hf, (fw, fh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        est.person_flow = self._dis_person.calc(aligned, cur, None)
        est.person_flow_scale = sd
