"""Register every frame of a clip to the world canvas (= coordinates of frame 0).

Three modes, which are also the moving-camera baselines in the evaluation:

  "none"      identity. Afterimages are stuck to the screen and slide through
              the world when the camera moves.
  "chained"   frame-to-frame homographies multiplied together. Each step adds
              a little error and the errors compound, so afterimages creep.
  "keyframe"  (ours) each frame is matched directly to a keyframe whose canvas
              homography is already fixed. A new keyframe is promoted only when
              the view has moved far from every existing one, so the error
              grows with the number of keyframe hops (a handful) instead of the
              number of frames (hundreds). When the camera pans back, the
              nearest keyframe is an old one, so the loop closes by itself.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .features import Features, background_mask, extract, match
from .homography import apply_h, ransac_homography, reprojection_error


@dataclass
class Registration:
    Hs: np.ndarray                                  # (N, 3, 3) frame -> canvas
    keyframes: list = field(default_factory=list)   # frame indices promoted to keyframes
    stats: list = field(default_factory=list)       # per frame: dict(ok, ref, matches, inliers, ratio, rmse)

    def summary(self) -> dict:
        ok = [s for s in self.stats if s.get("ok")]
        return {"frames": len(self.Hs), "keyframes": len(self.keyframes),
                "failure_rate": 1.0 - len(ok) / max(1, len(self.stats)),
                "mean_inlier_ratio": float(np.mean([s["ratio"] for s in ok])) if ok else 0.0,
                "mean_reproj_rmse": float(np.mean([s["rmse"] for s in ok])) if ok else 0.0}


def estimate_pair(fa: Features, fb: Features, thresh: float = 3.0, min_inliers: int = 15, seed: int = 0):
    """Homography a -> b from feature matches. Returns (H, stats) or (None, stats)."""
    ia, ib = match(fa, fb)
    stats = {"ok": False, "matches": int(len(ia)), "inliers": 0, "ratio": 0.0, "rmse": 0.0}
    if len(ia) < min_inliers:
        return None, stats
    H, inl = ransac_homography(fa.pts[ia], fb.pts[ib], thresh=thresh, seed=seed)
    if H is None or inl.sum() < min_inliers:
        return None, stats
    err = reprojection_error(H, fa.pts[ia][inl], fb.pts[ib][inl])
    stats.update(ok=True, inliers=int(inl.sum()), ratio=float(inl.mean()), rmse=float(np.sqrt((err ** 2).mean())))
    return H, stats


def register_sequence(get_gray, n: int, get_alpha=None, mode: str = "keyframe", scale: float = 1.0,
                      kf_shift: float = 0.2, min_inliers: int = 15, progress=None) -> Registration:
    """get_gray(i) -> uint8 gray frame; get_alpha(i) -> matte or None (person is masked out when given).
    kf_shift: promote a keyframe when the view centre is this fraction of the frame width away from all keyframes."""
    Hs = np.tile(np.eye(3), (n, 1, 1))
    if mode == "none" or n == 0:
        return Registration(Hs, [0] if n else [], [{"ok": True, "ratio": 1.0, "rmse": 0.0}] * n)

    def feats(i):
        gray = get_gray(i)
        mask = background_mask(get_alpha(i)) if get_alpha is not None else None
        return extract(gray, mask, scale=scale), gray.shape

    f0, (h, w) = feats(0)
    centre = np.array([w / 2.0, h / 2.0])
    reg = Registration(Hs, [0], [{"ok": True, "ref": 0, "matches": 0, "inliers": 0, "ratio": 1.0, "rmse": 0.0}])

    if mode == "chained":
        prev = f0
        for i in range(1, n):
            cur, _ = feats(i)
            H, st = estimate_pair(cur, prev, min_inliers=min_inliers, seed=i)
            Hs[i] = Hs[i - 1] @ H if H is not None else Hs[i - 1]
            Hs[i] /= Hs[i][2, 2]
            reg.stats.append({**st, "ref": i - 1})
            prev = cur
            if progress:
                progress(i)
        return reg

    # --- keyframe re-anchoring ---
    kfs = [{"idx": 0, "H": np.eye(3), "feat": f0, "centre": centre}]
    cur = 0
    for i in range(1, n):
        f, _ = feats(i)
        predicted = apply_h(Hs[i - 1], centre)            # where this frame probably sits on the canvas
        order = sorted(range(len(kfs)), key=lambda k: np.linalg.norm(kfs[k]["centre"] - predicted))
        order = [cur] + [k for k in order if k != cur]
        H = st = None
        for k in order[:3]:                               # current keyframe first, then the nearest others
            H, st = estimate_pair(f, kfs[k]["feat"], min_inliers=min_inliers, seed=i)
            if H is not None:
                break
        if H is None:                                     # lost: hold the last pose and try again next frame
            Hs[i] = Hs[i - 1]
            reg.stats.append({**st, "ref": kfs[cur]["idx"]})
            continue
        Hs[i] = kfs[k]["H"] @ H
        Hs[i] /= Hs[i][2, 2]
        reg.stats.append({**st, "ref": kfs[k]["idx"]})

        c = apply_h(Hs[i], centre)
        dists = [np.linalg.norm(kf["centre"] - c) for kf in kfs]
        nearest = int(np.argmin(dists))
        if dists[nearest] > kf_shift * w and st["inliers"] >= 2 * min_inliers:
            kfs.append({"idx": i, "H": Hs[i].copy(), "feat": f, "centre": c})
            reg.keyframes.append(i)
            cur = len(kfs) - 1
        else:
            cur = nearest
        if progress:
            progress(i)
    return reg
