"""A synthetic scene with known camera motion and a known person mask."""

from __future__ import annotations

import cv2
import numpy as np


def make_world(w: int, h: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, (h // 8, w // 8, 3), dtype=np.uint8)
    world = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    for _ in range(260):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        sz = int(rng.integers(6, 40))
        color = tuple(int(c) for c in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.rectangle(world, (x, y), (x + sz, y + sz), color, -1)
        else:
            cv2.circle(world, (x, y), sz // 2, color, -1)
    return cv2.GaussianBlur(world, (3, 3), 0)


def camera_h(tx: float, ty: float, zoom: float = 1.0, rot_deg: float = 0.0, persp: float = 0.0,
             center=(0.0, 0.0)) -> np.ndarray:
    """World -> image homography."""
    cx, cy = center
    c, s = np.cos(np.radians(rot_deg)) * zoom, np.sin(np.radians(rot_deg)) * zoom
    T1 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], float)
    R = np.array([[c, -s, 0], [s, c, 0], [persp, 0, 1]], float)
    T2 = np.array([[1, 0, cx - tx], [0, 1, cy - ty], [0, 0, 1]], float)
    return T2 @ R @ T1


class Scene:
    def __init__(self, w: int = 640, h: int = 360, seed: int = 0):
        self.w, self.h = w, h
        self.world = make_world(2 * w, 2 * h, seed)
        self.offset = np.array([w / 2, h / 2])  # view starts in the middle of the world

    def render(self, cam: np.ndarray, person_xy: tuple[float, float] | None, radius=(22, 60)):
        """Render the view through camera ``cam`` (world->image) with the
        person centered at world coords ``person_xy``. Returns (frame, mask)."""
        world = self.world.copy()
        pmask = np.zeros(world.shape[:2], np.float32)
        if person_xy is not None:
            x, y = int(person_xy[0]), int(person_xy[1])
            rx, ry = radius
            cv2.ellipse(pmask, (x, y), (rx, ry), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
            cv2.circle(pmask, (x, y - ry - 14), 16, 1.0, -1, cv2.LINE_AA)
            body = np.zeros_like(world)
            body[:] = (60, 90, 200)
            stripes = (np.arange(world.shape[0]) // 6 % 2 == 0)
            body[stripes] = (230, 220, 210)
            m = pmask[..., None]
            world = (world * (1 - m) + body * m).astype(np.uint8)
        size = (self.w, self.h)
        frame = cv2.warpPerspective(world, cam, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        mask = cv2.warpPerspective(pmask, cam, size, flags=cv2.INTER_LINEAR)
        return frame, np.clip(mask, 0, 1)

    def cam(self, tx=0.0, ty=0.0, **kw) -> np.ndarray:
        """Camera looking at the view center, shifted by (tx, ty) world pixels."""
        ox, oy = self.offset
        return camera_h(ox + tx, oy + ty, center=(ox + self.w / 2, oy + self.h / 2), **kw)


class OracleSegmenter:
    """Returns whatever mask was queued for the next frame."""

    def __init__(self):
        self.next_mask: np.ndarray | None = None
        self.queue: list[np.ndarray] = []

    def __call__(self, frame, ts):
        if self.queue:
            return self.queue.pop(0)
        return self.next_mask if self.next_mask is not None else np.zeros(frame.shape[:2], np.float32)


def person_mask(shape, xy, radius=(22, 60)) -> np.ndarray:
    m = np.zeros(shape, np.float32)
    x, y = int(xy[0]), int(xy[1])
    rx, ry = radius
    cv2.ellipse(m, (x, y), (rx, ry), 0, 0, 360, 1.0, -1, cv2.LINE_AA)
    cv2.circle(m, (x, y - ry - 14), 16, 1.0, -1, cv2.LINE_AA)
    return m


PERSON_COLORS = [((60, 90, 200), (230, 220, 210)), ((30, 120, 240), (20, 40, 90)), ((200, 60, 160), (240, 240, 90))]


def render_people(sc: Scene, cam: np.ndarray, people: list[tuple[float, float]], radius=(22, 60), ids=None,
                  hair=None):
    """Render several people (later ones in front; ``ids`` pick their clothes;
    ``hair`` gives everyone's head that same color).
    Returns (frame, union mask, per-person visible masks) in image coords."""
    ids = list(range(len(people))) if ids is None else ids
    world = sc.world.copy()
    visible = []
    covered = np.zeros(world.shape[:2], np.float32)
    for k, xy in reversed(list(enumerate(people))):  # front-most first
        m = person_mask(world.shape[:2], xy, radius)
        vis = m * (1 - covered)
        covered = np.maximum(covered, m)
        visible.append((k, vis))
    visible.sort()
    stripes = (np.arange(world.shape[0]) // 6 % 2 == 0)
    for k, vis in visible:
        body = np.zeros_like(world)
        c0, c1 = PERSON_COLORS[ids[k] % len(PERSON_COLORS)]
        body[:] = c0
        body[stripes] = c1
        if hair is not None:
            x, y = int(people[k][0]), int(people[k][1])
            cv2.circle(body, (x, y - radius[1] - 14), 17, hair, -1)
        world = (world * (1 - vis[..., None]) + body * vis[..., None]).astype(np.uint8)
    size = (sc.w, sc.h)
    frame = cv2.warpPerspective(world, cam, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    warp = lambda m: np.clip(cv2.warpPerspective(m, cam, size, flags=cv2.INTER_LINEAR), 0, 1)  # noqa: E731
    return frame, warp(covered), [warp(v) for _, v in visible]
