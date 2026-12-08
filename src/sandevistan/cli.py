"""Command line interface: ``sandevistan live`` (default) and ``sandevistan video``."""

from __future__ import annotations

import argparse
import os
import sys

from .config import MOTION_MODES, EffectConfig
from .palette import PALETTES
from .people import Selection, parse_point
from .segmentation import MODELS
from .timeline import Schedule, parse_timestamp


def _effect_args(p: argparse.ArgumentParser) -> None:
    d = EffectConfig()
    g = p.add_argument_group("effect")
    g.add_argument("--model", choices=sorted(MODELS), default="multiclass",
                   help="person segmentation model (default: multiclass, best for full body)")
    g.add_argument("--model-path", help="use a local MediaPipe .tflite segmentation model instead")
    g.add_argument("--motion", choices=MOTION_MODES, default=d.motion_mode,
                   help="how the trail follows camera motion (default: %(default)s)")
    g.add_argument("--trail", type=float, default=d.trail_half_life, metavar="SEC",
                   help="trail half-life in seconds; bigger = longer trail (default: %(default)s)")
    g.add_argument("--echo-every", type=float, default=d.echo_every, metavar="SEC",
                   help="seconds between afterimages; 0 = continuous fading ribbon (default). e.g. 0.1 = separate"
                        " copies that don't fade, keeping the newest --echoes")
    g.add_argument("--echoes", type=int, default=d.echo_count, metavar="N",
                   help="how many afterimages to keep with --echo-every (default: %(default)s)")
    g.add_argument("--trail-right", type=float, default=d.trail_right, metavar="SPEED",
                   help="afterimages drift right at SPEED frame widths per second (negative = left), as if the"
                        " camera were travelling with the person (default: off)")
    g.add_argument("--opacity", type=float, default=d.stamp_opacity, help="afterimage opacity 0-1 (default: %(default)s)")
    g.add_argument("--palette", choices=PALETTES, default=d.palette)
    g.add_argument("--hue-speed", type=float, default=d.hue_speed, help="palette cycles per second (default: %(default)s)")
    g.add_argument("--transition", type=float, default=d.transition, metavar="SEC",
                   help="fade in/out time when toggling (default: %(default)s)")
    g.add_argument("--green", type=float, default=d.green_strength, help="background green strength 0-1")
    g.add_argument("--glow", type=float, default=d.glow_strength,
                   help="trail glow strength, 0 disables (default: %(default)s)")
    g.add_argument("--bg-brightness", type=float, default=d.bg_brightness,
                   help="brightness of the green background, 1 = full neon (default: %(default)s)")
    g.add_argument("--echo-brightness", type=float, default=d.echo_brightness,
                   help="brightness of the afterimages, 1 = full neon (default: %(default)s)")
    g.add_argument("--no-interpolate", action="store_true",
                   help="don't synthesize in-between afterimages during fast motion")


def _config(a: argparse.Namespace) -> EffectConfig:
    return EffectConfig(
        motion_mode=a.motion, trail_half_life=a.trail, stamp_opacity=a.opacity, palette=a.palette,
        hue_speed=a.hue_speed, transition=a.transition, green_strength=a.green, glow_strength=a.glow,
        interpolate=not a.no_interpolate, echo_every=a.echo_every, echo_count=a.echoes, trail_right=a.trail_right,
        bg_brightness=a.bg_brightness, echo_brightness=a.echo_brightness,
    )


def _point(text: str) -> tuple[float, float]:
    try:
        return parse_point(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sandevistan", description="Sandevistan afterimage effect.")
    sub = p.add_subparsers(dest="command")

    live = sub.add_parser("live", help="run on a live camera (default)")
    live.add_argument("--camera", type=int, default=0, help="camera index (default: 0)")
    live.add_argument("--width", type=int, default=1280, help="requested capture width")
    live.add_argument("--height", type=int, default=720, help="requested capture height")
    live.add_argument("--process-width", type=int, default=960,
                      help="downscale frames to this width before processing (0 = full size)")
    live.add_argument("--no-mirror", action="store_true", help="don't mirror the camera image")
    live.add_argument("--record", metavar="FILE.mp4", help="also record the output to a video file")
    live.add_argument("--start-on", action="store_true", help="start with the effect engaged")
    _effect_args(live)

    video = sub.add_parser("video", help="process a recorded video file")
    video.add_argument("input", help="input video file")
    video.add_argument("-o", "--output", help="output file (default: <input>_sandevistan.mp4)")
    when = video.add_mutually_exclusive_group(required=True)
    when.add_argument("--ranges", metavar="SPEC",
                      help="when the effect is on, e.g. '1.5-4, 0:06-0:08.25, 12-end'")
    when.add_argument("--toggles", metavar="SPEC",
                      help="moments the effect flips on/off, e.g. '1.5, 4, 6' (on at 1.5, off at 4, on at 6)")
    when.add_argument("--always", action="store_true", help="effect on for the whole video")
    video.add_argument("--max-width", type=int, default=0, help="downscale to this width first (0 = keep size)")
    video.add_argument("--preview", action="store_true", help="show frames while rendering")
    video.add_argument("--no-audio", action="store_true", help="don't copy the input's audio track")
    _effect_args(video)
    who = video.add_argument_group("who gets the effect (default: everyone)")
    pick = who.add_mutually_exclusive_group()
    pick.add_argument("--pick", action="store_true",
                      help="open a window to click the person/people who get the effect; everyone else"
                           " is treated as background")
    pick.add_argument("--target", metavar="X,Y", action="append", type=_point,
                      help="give the effect to the person at X,Y (fractions of the frame width/height)"
                           " at --select-at; repeat for several people")
    pick.add_argument("--nobody", action="store_true",
                      help="give the effect to nobody: every person is treated as background")
    who.add_argument("--select-at", metavar="TIME",
                     help="when --pick opens / --target applies (default: when the effect first turns on)")
    return p


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("live", "video", "-h", "--help"):
        argv.insert(0, "live")
    args = build_parser().parse_args(argv)
    cfg = _config(args)

    from .segmentation import MediaPipeSegmenter

    if args.command == "video":
        from .video import process_video

        if args.always:
            schedule = Schedule([(0.0, float("inf"))])
        elif args.ranges:
            schedule = Schedule.from_ranges(args.ranges)
        else:
            schedule = Schedule.from_toggles(args.toggles)
        out = args.output or f"{os.path.splitext(args.input)[0]}_sandevistan.mp4"
        print(f"Effect on: {schedule.describe()}", file=sys.stderr)
        if args.select_at is not None:
            select_at = parse_timestamp(args.select_at)
        else:
            select_at = schedule.ranges[0][0] if schedule.ranges else 0.0
        selection = None
        if args.pick:
            from .picker import PickerCancelled, pick_people, print_selection

            seg = MediaPipeSegmenter(args.model, args.model_path)
            try:
                selection = pick_people(args.input, seg, args.max_width or None, select_at)
            except PickerCancelled:
                sys.exit("Cancelled.")
            finally:
                seg.close()
            print_selection(selection)
        elif args.target:
            selection = Selection(args.target, select_at)
        elif args.nobody:
            selection = Selection([], select_at)

        seg = MediaPipeSegmenter(args.model, args.model_path)
        try:
            process_video(args.input, out, schedule, cfg, seg, max_width=args.max_width or None,
                          preview=args.preview, keep_audio=not args.no_audio, selection=selection)
        finally:
            seg.close()
    else:
        from .live import run_live

        seg = MediaPipeSegmenter(args.model, args.model_path)
        try:
            run_live(cfg, seg, camera=args.camera, width=args.width, height=args.height,
                     process_width=args.process_width or None, mirror=not args.no_mirror,
                     record=args.record, start_active=args.start_on)
        finally:
            seg.close()
