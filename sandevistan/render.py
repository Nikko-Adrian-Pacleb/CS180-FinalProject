"""The compositor: one output frame from a background, subjects and their trails.

Layer order, bottom to top (all math in linear light):

    world        the background, graded dark/teal (and darkened by clone shadows)
    afterimages  every live afterimage, re-projected from the world canvas into
                 the current view, tinted by its hue, faded by its age;
                 Porter-Duff "over" or additive
    bloom        blurred copy of the afterimage layer, added
    subjects     the live cut-outs, ungraded, far-to-near

Views: every afterimage stores H_a (crop -> canvas). To draw it in a view with
canvas -> view transform V we warp by V @ H_a. For the plain camera view of
frame t, V = inv(H_t); for a static camera everything is the identity and the
warp reduces to pasting the crop back where it was cut.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .color import hue_color, to_display, to_linear
from .config import Config
from .filters import bloom, laplacian_blend
from .look import grade_world, shift_x
from .registration.homography import apply_h, translation
from .trail import Trail


@dataclass
class Subject:
    frame: np.ndarray                 # RGB uint8 frame the subject is cut from
    alpha: np.ndarray                 # float32 matte, same size
    H: np.ndarray = field(default_factory=lambda: np.eye(3))   # frame -> canvas
    key: int = 0                      # which trail this subject feeds (one per clone)
    shadow: np.ndarray | None = None  # optional (H, W) darkening in [0, 1], frame coordinates
    hue_offset: float = 0.0           # shifts this subject's trail hues (one hue family per clone)


def _is_identity(M: np.ndarray, tol: float = 1e-6) -> bool:
    return bool(np.abs(M / M[2, 2] - np.eye(3)).max() < tol)


def project_patch(arrays: list, M: np.ndarray, out_w: int, out_h: int):
    """Warp same-size arrays by M (patch pixels -> view pixels) into the smallest
    view rectangle that contains them. Returns ((x0, y0, x1, y1), warped) or None
    if the patch lands outside the view. Pure integer translations are sliced, not resampled."""
    ph, pw = arrays[0].shape[:2]
    M = M / M[2, 2]
    tx, ty = M[0, 2], M[1, 2]
    if (np.abs(M[:2, :2] - np.eye(2)).max() < 1e-6 and np.abs(M[2, :2]).max() < 1e-9
            and abs(tx - round(tx)) < 1e-3 and abs(ty - round(ty)) < 1e-3):
        tx, ty = int(round(tx)), int(round(ty))
        x0, y0, x1, y1 = max(tx, 0), max(ty, 0), min(tx + pw, out_w), min(ty + ph, out_h)
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1, y1), [a[y0 - ty:y1 - ty, x0 - tx:x1 - tx] for a in arrays]

    corners = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float64)
    if (np.c_[corners, np.ones(4)] @ M[2] <= 1e-6).any():      # patch crosses the camera's horizon
        return None
    pc = apply_h(M, corners)
    x0, y0 = max(int(np.floor(pc[:, 0].min())), 0), max(int(np.floor(pc[:, 1].min())), 0)
    x1, y1 = min(int(np.ceil(pc[:, 0].max())) + 1, out_w), min(int(np.ceil(pc[:, 1].max())) + 1, out_h)
    if x1 <= x0 or y1 <= y0:
        return None
    Mr = translation(-x0, -y0) @ M
    return (x0, y0, x1, y1), [cv2.warpPerspective(a, Mr, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR) for a in arrays]


class Renderer:
    """Stateful: holds one Trail per subject key. Call `render` on consecutive frames."""

    def __init__(self, cfg: Config, size, fps: float):
        self.cfg = cfg
        self.w, self.h = size
        self.fps = fps
        self.scale = self.h / 1080.0          # look parameters are specified for 1080p
        self.trails: dict[int, Trail] = {}
        self.activity = 0.0                   # 0..1, eases toward 1 while any afterimage is alive

    def _trail(self, s: Subject) -> Trail:
        if s.key not in self.trails:
            self.trails[s.key] = Trail(self.cfg.trail, self.cfg.look, self.fps,
                                       rim_sigma=max(0.8, self.cfg.look.rim_sigma * self.scale),
                                       hue_offset=s.hue_offset)
        return self.trails[s.key]

    def render(self, t: int, background: np.ndarray, subjects: list, V: np.ndarray | None = None) -> np.ndarray:
        """background: RGB uint8 already in view coordinates, size (w, h).
        subjects: list of Subject. V: canvas -> view (None = identity)."""
        look = self.cfg.look
        V = np.eye(3) if V is None else V
        w, h = self.w, self.h

        # 1. Feed the trails (may spawn afterimages from the current frame).
        prepared = []
        for s in subjects:
            alpha = (s.alpha > 0.5).astype(np.float32) if look.hard_mask else s.alpha
            lin = to_linear(s.frame, look.linear)
            trail = self._trail(s)
            trail.update(t, lin, alpha, s.H)
            M = V @ s.H
            foot = apply_h(M, (trail.stats["cx"], trail.stats["y1"]))[1] if trail.stats else -np.inf
            prepared.append((foot, s, lin, alpha, M))

        # 2. World: shadows, then grade.
        world = to_linear(background, look.linear)
        for _, s, _, _, M in prepared:
            if s.shadow is not None:
                sh = s.shadow if _is_identity(M) else cv2.warpPerspective(s.shadow, M, (w, h))
                world = world * (1.0 - sh[..., None])
        live = [item for trail in self.trails.values() for item in trail.alive(t)]
        self.activity += 0.15 * ((1.0 if live else 0.0) - self.activity)
        world = grade_world(world, look, self.activity if look.grade_follow_activity else 1.0)

        # 3. Afterimage layer: premultiplied color C and coverage A, in view coordinates.
        C = np.zeros((h, w, 3), np.float32)
        A = np.zeros((h, w), np.float32)
        ts, rs = look.tint_strength, look.rim_strength
        for item, opacity, hue in sorted(live, key=lambda x: x[0].born):
            color = hue_color(hue)
            pc = opacity * ((1.0 - ts) * item.pm_rgb + (ts * item.pm_lum + rs * item.rim)[..., None] * color)
            pa = opacity * item.alpha
            hit = project_patch([pc, pa], V @ item.H, w, h)
            if hit is None:
                continue
            (x0, y0, x1, y1), (pc, pa) = hit
            if look.blend == "add":
                C[y0:y1, x0:x1] += pc
            else:
                keep = 1.0 - pa
                C[y0:y1, x0:x1] = pc + keep[..., None] * C[y0:y1, x0:x1]
                A[y0:y1, x0:x1] = pa + keep * A[y0:y1, x0:x1]

        # 4. Chromatic fringing: slide R right and B left (color and coverage together).
        d = int(round(look.fringe_px * self.scale))
        if d > 0 and live:
            C = np.dstack([shift_x(C[..., 0], d), C[..., 1], shift_x(C[..., 2], -d)])
            A3 = np.dstack([shift_x(A, d), A, shift_x(A, -d)])
        else:
            A3 = A[..., None]

        # 5. Composite afterimages over the world, then add bloom.
        out = world + C if look.blend == "add" else C + (1.0 - A3) * world
        if look.bloom_strength > 0 and live:
            out = out + look.bloom_strength * bloom(C, look.bloom_levels)

        # 6. Live subjects on top, far to near (the lower the feet in view, the closer).
        for _, s, lin, alpha, M in sorted(prepared, key=lambda p: p[0]):
            if not _is_identity(M):
                lin = cv2.warpPerspective(lin, M, (w, h))
                alpha = cv2.warpPerspective(alpha, M, (w, h))
            lin = lin * look.subject_gain
            if look.subject_blend == "laplacian":
                out = laplacian_blend(lin, out, alpha, look.blend_levels)
            else:
                out = out + alpha[..., None] * (lin - out)
        return to_display(out, look.linear)
