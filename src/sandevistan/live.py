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
HELP = ("SPACE toggle   M motion   I in-betweens   P palette   C clear   D debug   H hud   Q quit"
        "   |   click: choose person (shift+click: add)   right-click: everyone")


def _text(img, s, org, scale=0.55, color=(255, 255, 255), thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _draw_hud(img: np.ndarray, effect: SandevistanEffect, fps: float) -> None:
    k = effect.intensity
    on = effect.toggle.active
    label = "SANDEVISTAN  ENGAGED" if on else "SANDEVISTAN  standby"
    _text(img, label, (16, 30), 0.7, (120, 255, 120) if on else (200, 200, 200), 2)
    x0, y0, bw = 16, 40, 200
    cv2.rectangle(img, (x0, y0), (x0 + bw, y0 + 8), (40, 40, 40), -1)
    cv2.rectangle(img, (x0, y0), (x0 + int(bw * k), y0 + 8), (90, 255, 90), -1)
    mo = effect.last_motion
    tm = effect.timings
    info = (
        f"{fps:4.1f} fps  {1000 * tm.get('total', 0):4.0f} ms   motion: {effect.cfg.motion_mode}"
        f" ({mo.inliers if mo else 0} pts)   in-betweens: "
        f"{effect.trail.last_inbetweens if effect.cfg.interpolate else 'off'}   palette: {effect.cfg.palette}"
    )
    _text(img, info, (16, 70), 0.45)
    tr = effect.tracker
    if tr.active:
        who = "effect on: chosen person" + ("" if tr.visible else " (out of view)")
    else:
        who = "effect on: everyone" + ("   (looking for the clicked person...)" if tr.pending else "")
    _text(img, who, (16, 92), 0.45, (120, 255, 120) if tr.active else (220, 220, 220))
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

    def on_mouse(event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            effect.select_people([(x, y)], add=bool(flags & cv2.EVENT_FLAG_SHIFTKEY))
        elif event == cv2.EVENT_RBUTTONDOWN:
            effect.select_everyone()

    cv2.setMouseCallback(WINDOW, on_mouse)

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
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.close()
            print(f"Saved recording to {record}", file=sys.stderr)
        cv2.destroyAllWindows()
