"""Live camera mode."""

from __future__ import annotations

import sys
import time
from collections import deque

import cv2
import numpy as np

from .config import MOTION_MODES, EffectConfig
from .effect import SandevistanEffect, render_debug
from .media import VideoWriter
from .palette import PALETTES
from .segmentation import Segmenter
from .video import resize_to_width

WINDOW = "Sandevistan"
HELP = "SPACE toggle   T world speed   M motion   I in-betweens   P palette   C clear   D debug   H hud   Q quit"
TIME_SCALES = (0.25, 0.1, 0.0, 1.0)
"""World speeds the T key cycles through: 0 freezes the world, 1 is normal speed."""


def next_time_scale(current: float) -> float:
    """The preset after the one closest to ``current``."""
    i = min(range(len(TIME_SCALES)), key=lambda j: abs(TIME_SCALES[j] - current))
    return TIME_SCALES[(i + 1) % len(TIME_SCALES)]


def _text(img, s, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def hud_text(effect: SandevistanEffect, fps: float) -> tuple[str, str, str]:
    """(status label, performance line, world-time line) for the HUD."""
    if effect.overheated:
        label = "SANDEVISTAN  OVERHEAT"
    elif effect.toggle.active:
        label = "SANDEVISTAN  ENGAGED"
    else:
        label = "SANDEVISTAN  standby"
    mo = effect.last_motion
    tm = effect.timings
    info = (
        f"{fps:4.1f} fps  {1000 * tm.get('total', 0):4.0f} ms   motion: {effect.cfg.motion_mode}"
        f" ({mo.inliers if mo else 0} pts)   in-betweens: "
        f"{effect.trail.last_inbetweens if effect.cfg.interpolate else 'off'}   palette: {effect.cfg.palette}"
    )
    world = f"world {effect.cfg.time_scale:g}x   lag {effect.clock.lag:.1f}s / {effect.clock.max_lag:g}s"
    return label, info, world


def _draw_hud(img: np.ndarray, effect: SandevistanEffect, fps: float) -> None:
    k = effect.intensity
    label, info, world = hud_text(effect, fps)
    if effect.overheated:
        color = (70, 70, 255)
    elif effect.toggle.active:
        color = (120, 255, 120)
    else:
        color = (200, 200, 200)
    _text(img, label, (16, 30), 0.7, color, 2)
    x0, y0, bw = 16, 40, 200
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + 8), (40, 40, 40), -1)
    cv2.rectangle(img, (x0, y0), (x0 + int(bw * k), y0 + 8), (90, 255, 90), -1)
    # Heat: how far the world has fallen behind, yellow to red as it nears overheating.
    heat = effect.clock.heat
    y1 = y0 + 13
    cv2.rectangle(img, (x0, y1), (x0 + bw, y1 + 6), (40, 40, 40), -1)
    cv2.rectangle(img, (x0, y1), (x0 + int(bw * heat), y1 + 6), (0, int(40 + 200 * (1 - heat)), 255), -1)
    _text(img, world, (x0 + bw + 12, y1 + 7), 0.45)
    _text(img, info, (16, 84), 0.45)
    _text(img, HELP, (16, img.shape[0] - 14), 0.42, (220, 220, 220))


def open_camera(index: int, width: int, height: int) -> cv2.VideoCapture:
    backend = cv2.CAP_AVFOUNDATION if sys.platform == "darwin" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        hint = (
            " On macOS, allow camera access for your terminal app in System Settings >"
            " Privacy & Security > Camera, then restart the terminal."
            if sys.platform == "darwin" else ""
        )
        raise RuntimeError(f"could not open camera {index}.{hint}")
    return cap


def run_live(
    cfg: EffectConfig,
    segmenter: Segmenter,
    camera: int = 0,
    width: int = 1280,
    height: int = 720,
    process_width: int | None = 960,
    mirror: bool = True,
    record: str | None = None,
    start_active: bool = False,
) -> None:
    cap = open_camera(camera, width, height)
    effect = SandevistanEffect(cfg, segmenter, start_active=start_active)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    writer: VideoWriter | None = None
    rec_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if not 1 <= rec_fps <= 120:
        rec_fps = 30.0
    rec_start = 0.0
    written = 0

    show_hud, debug = True, False
    frame_times: deque[float] = deque(maxlen=30)
    t0 = last = time.perf_counter()
    failures = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                failures += 1
                if failures > 30:
                    raise RuntimeError("camera stopped delivering frames")
                time.sleep(0.01)
                continue
            failures = 0
            if mirror:
                frame = cv2.flip(frame, 1)
            frame = resize_to_width(frame, process_width)

            now = time.perf_counter()
            dt = min(now - last, 0.1)
            last = now
            frame_times.append(now)
            fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0]) if len(frame_times) > 1 else 0.0

            out = effect.process(frame, now - t0, dt)

            if record:
                if writer is None:
                    writer = VideoWriter(record, out.shape[1], out.shape[0], rec_fps)
                    rec_start = now
                # Duplicate/drop frames so the recording plays back in real time.
                due = int((now - rec_start) * rec_fps) + 1
                while written < due:
                    writer.write(out)
                    written += 1

            view = render_debug(out, effect) if debug else out.copy()
            if show_hud:
                _draw_hud(view, effect, fps)
            cv2.imshow(WINDOW, view)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                effect.toggle_effect()
            elif key == ord("d"):
                debug = not debug
            elif key == ord("h"):
                show_hud = not show_hud
            elif key == ord("c"):
                effect.clear_trail()
            elif key == ord("i"):
                cfg.interpolate = not cfg.interpolate
            elif key == ord("m"):
                effect.set_motion_mode(MOTION_MODES[(MOTION_MODES.index(cfg.motion_mode) + 1) % len(MOTION_MODES)])
            elif key == ord("p"):
                cfg.palette = PALETTES[(PALETTES.index(cfg.palette) + 1) % len(PALETTES)]
            elif key == ord("t"):
                effect.set_time_scale(next_time_scale(cfg.time_scale))
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.close()
            print(f"Saved recording to {record}", file=sys.stderr)
        cv2.destroyAllWindows()
