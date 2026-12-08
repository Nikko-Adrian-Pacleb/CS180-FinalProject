"""Apply the effect to a recorded video, switching it on/off at given timestamps."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2

from .config import EffectConfig
from .effect import SandevistanEffect
from .media import VideoWriter
from .people import Selection
from .segmentation import Segmenter
from .timeline import Schedule


def resize_to_width(frame, max_width: int | None):
    if not max_width or frame.shape[1] <= max_width:
        return frame
    s = max_width / frame.shape[1]
    return cv2.resize(frame, (max_width, int(round(frame.shape[0] * s / 2)) * 2), interpolation=cv2.INTER_AREA)


def process_video(
    input_path: str | Path,
    output_path: str | Path,
    schedule: Schedule,
    cfg: EffectConfig,
    segmenter: Segmenter,
    max_width: int | None = None,
    preview: bool = False,
    keep_audio: bool = True,
    quiet: bool = False,
    selection: Selection | None = None,
) -> int:
    """Render ``input_path`` to ``output_path``. Returns the number of frames written.

    With a ``selection`` only the chosen people get the effect, from
    ``selection.time`` on; everyone else, and everyone before then, is background."""
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"could not open video {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1 or fps > 240:
        fps = 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"{input_path} has no readable frames")
    frame = resize_to_width(frame, max_width)
    h, w = frame.shape[:2]

    effect = SandevistanEffect(cfg, segmenter, start_active=schedule.active_at(0.0))
    to_select = None
    if selection is not None:
        # Everyone is background until the chosen people are picked up at
        # selection.time (or for the whole video if nobody was chosen).
        effect.select_nobody()
        if selection.points:
            to_select = selection
            first_on = next((a for a, _ in schedule.ranges), None)
            if not quiet and first_on is not None and first_on < selection.time - 0.5 / fps:
                print(f"Note: the effect starts at {first_on:.2f}s but people are selected at"
                      f" {selection.time:.2f}s; until then everyone is background.", file=sys.stderr)
    writer = VideoWriter(output_path, w, h, fps, audio_from=input_path if keep_audio else None)
    window = "Sandevistan (video)"
    started = last_print = time.perf_counter()
    prev_t = 0.0
    i = 0
    try:
        while ok:
            # Frame index gives a deterministic clock; it is what the
            # timestamps in the schedule are measured against.
            t = i / fps
            effect.set_active(schedule.active_at(t))
            if to_select is not None and t >= to_select.time - 0.5 / fps:
                effect.select_people(to_select.pixels(w, h))
                to_select = None
            out = effect.process(frame, t, t - prev_t)
            writer.write(out)
            prev_t = t
            i += 1

            if preview:
                cv2.imshow(window, out)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    print("\nStopped early.", file=sys.stderr)
                    break
            now = time.perf_counter()
            if not quiet and (now - last_print > 0.5):
                last_print = now
                rate = i / (now - started)
                pct = f" {100 * i / total:5.1f}%" if total else ""
                state = "ON " if effect.toggle.active else "off"
                if effect.tracker.active:
                    state += "  chosen: " + ("in view" if effect.tracker.visible else "out of view")
                print(f"\r  frame {i}/{total or '?'}{pct}  t={t:6.2f}s  effect {state}  {rate:5.1f} fps",
                      end="", file=sys.stderr, flush=True)

            ok, frame = cap.read()
            if ok:
                frame = resize_to_width(frame, max_width)
    finally:
        cap.release()
        writer.close()
        if preview:
            cv2.destroyWindow(window)
    failed = effect.tracker.failed_points
    if failed and not quiet:
        pts = ", ".join(f"({x / w:.3f}, {y / h:.3f})" for x, y in failed)
        print(f"\nWarning: no person found at {pts}; those were ignored.", file=sys.stderr)
    if not quiet:
        print(f"\r  wrote {i} frames to {output_path} in {time.perf_counter() - started:.1f}s" + " " * 20,
              file=sys.stderr)
    return i
