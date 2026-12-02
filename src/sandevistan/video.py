"""Apply the effect to a recorded video, switching it on/off at given timestamps."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2

from .config import EffectConfig
from .effect import SandevistanEffect
from .media import VideoWriter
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
) -> int:
    """Render ``input_path`` to ``output_path``. Returns the number of frames written."""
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
    writer = VideoWriter(output_path, w, h, fps, audio_from=input_path if keep_audio else None)
    window = "Sandevistan (video)"
    started = last_print = time.perf_counter()
    prev_t = 0.0
    i = 0
    was_overheated = False
    try:
        while ok:
            # Frame index gives a deterministic clock; it is what the
            # timestamps in the schedule are measured against.
            t = i / fps
            effect.set_active(schedule.active_at(t))
            out = effect.process(frame, t, t - prev_t)
            writer.write(out)
            prev_t = t
            i += 1

            if effect.overheated and not was_overheated:
                print(f"{'' if quiet else chr(10)}  overheated at t={t:.2f}s: the world fell {cfg.max_lag:g}s behind,"
                      " so the effect switched off early. Shorten the range, raise --max-lag, or use"
                      " --time-scale 1 for the original effect without slow motion.", file=sys.stderr)
            was_overheated = effect.overheated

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
                print(f"\r  frame {i}/{total or '?'}{pct}  t={t:6.2f}s  effect {state}  lag {effect.clock.lag:3.1f}s"
                      f"  {rate:5.1f} fps", end="", file=sys.stderr, flush=True)

            ok, frame = cap.read()
            if ok:
                frame = resize_to_width(frame, max_width)
    finally:
        cap.release()
        writer.close()
        if preview:
            cv2.destroyWindow(window)
    if not quiet:
        print(f"\r  wrote {i} frames to {output_path} in {time.perf_counter() - started:.1f}s" + " " * 20,
              file=sys.stderr)
    return i
