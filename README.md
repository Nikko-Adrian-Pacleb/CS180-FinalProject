# Sandevistan

A real-time afterimage effect in the style of the Sandevistan from *Cyberpunk: Edgerunners*. The app cuts the person out of a live camera feed or a recorded video and leaves a trail of colorful afterimages behind them as they move. While the effect is on, everything except the person is graded neon green and slowed down: the world runs at a quarter of real speed while the person keeps moving in real time (see [Time dilation](#time-dilation)).

## Quick start

```bash
uv sync
uv run sandevistan            # live camera; press SPACE to engage
```

The first run downloads a small MediaPipe segmentation model (about 16 MB) to `~/.cache/sandevistan`. You can change that location with `SANDEVISTAN_CACHE`.

On macOS, give your terminal camera access in **System Settings → Privacy & Security → Camera**.

## Live camera

```bash
uv run sandevistan live --camera 0 --record take1.mp4
```

| Key   | Action |
|-------|--------|
| Space | Turn the effect on or off (smooth fade) |
| T     | Cycle the world speed: 0.25 → 0.1 → 0 (frozen) → 1 (normal) |
| M     | Cycle the camera-motion mode: `homography` → `dense` → `none` |
| I     | Turn in-between afterimages on or off |
| P     | Cycle the palette |
| C     | Clear the trail |
| D     | Debug view (person mask plus tracked background points) |
| H     | Show or hide the HUD |
| Q / Esc | Quit |

Frames are scaled to `--process-width` (default 960) before processing. If you need more frames per second, use `--model selfie`, which runs at about 3 ms per frame compared with about 17 ms for the default `multiclass` model. The trade-off is that `selfie` segments full bodies less cleanly.

## Recorded video

Give the times when the effect should be on, using any of these formats: `SS`, `SS.ms`, `MM:SS`, `HH:MM:SS.ms`.

```bash
# on from 1.5s to 4s, and from 0:06 to 0:08.25, and from 12s to the end
uv run sandevistan video clip.mp4 --ranges "1.5-4, 0:06-0:08.25, 12-end"

# flip on at 1.5s, off at 4s, on again at 6s
uv run sandevistan video clip.mp4 --toggles "1.5, 4, 6" -o out.mp4

uv run sandevistan video clip.mp4 --always --preview
```

Each switch fades over `--transition` seconds instead of cutting. The output is H.264 and keeps the original audio, encoded with the ffmpeg build that ships with `imageio-ffmpeg`.

## Time dilation

While the effect is on, the world slows down but the person doesn't. Anything that isn't a person, like a tossed ball, pouring water or a swinging door, moves at a quarter of real speed, while the person and their trail stay live. When the effect turns off, the world fast-forwards through the seconds it missed and reaches the present exactly as the fade ends.

| Flag | Default | Meaning |
|------|---------|---------|
| `--time-scale R` | 0.25 | World speed while the effect is on. `0` freezes the world; `1` turns time dilation off and gives the original effect. |
| `--max-lag SEC` | 4.0 | How far the world may fall behind before the effect overheats. |
| `--time-interp` | flow | How the slowed world is filled in between real frames: `flow` (moved along optical flow), `blend` (cross-fade) or `nearest` (held, so it steps). |

In live mode, **T** cycles the world speed. The HUD shows the speed, how far behind the world is, and a heat bar.

**Overheat.** Slow motion makes the world fall further behind every second: at `--time-scale 0.25` it loses 0.75 s per second. When the lag reaches `--max-lag`, the effect overheats. It shuts itself off, the world fast-forwards back, and Space does nothing until the world has caught up. In video mode, a range that's too long ends early and the run prints a warning. That includes `--always`: with the defaults, the effect switches off about 5.3 s in (`max-lag / (1 − time-scale)`). Raise `--max-lag`, or use `--time-scale 1` for the original effect with no time limit.

**Memory.** Past frames are kept at the processing size, about W × H × 4 bytes each. At 960×540 and 30 fps, the default 4 s buffer is about 250 MB. For large videos, use `--max-width` or a lower `--max-lag`.

## Tuning

Live and video modes take the same flags:

| Flag | Default | Meaning |
|------|---------|---------|
| `--trail SEC` | 0.30 | Trail half-life. Higher values give a longer trail. |
| `--opacity` | 0.75 | Opacity of each afterimage |
| `--palette` | edgerunners | `edgerunners`, `rainbow` or `cyber` |
| `--hue-speed` | 0.9 | Palette cycles per second |
| `--transition SEC` | 0.45 | Fade time when the effect turns on or off |
| `--motion` | homography | How the trail follows camera motion (see below) |
| `--green` / `--glow` | 1.0 / 0.55 | Strength of the background grade and of the trail bloom |
| `--no-interpolate` | | Turns off in-between afterimages |
| `--time-scale` / `--max-lag` / `--time-interp` | 0.25 / 4.0 / flow | World speed, overheat limit and in-between method (see [Time dilation](#time-dilation)) |

## How it works

Each frame goes through these steps, in `src/sandevistan/effect.py`:

1. **Segment** the person with MediaPipe's ImageSegmenter in synchronous VIDEO mode. Because it is synchronous, the mask always belongs to the exact frame it is composited onto, so the mask doesn't lag the person.
2. **Estimate camera motion** (`motion.py`). Lucas–Kanade optical flow tracks corners on the background only, with the person masked out and a forward/backward consistency check. RANSAC fits those tracks to a full 3×3 homography. `dense` mode adds a smoothed residual from DIS dense optical flow, so parts of the scene at different depths can move differently (parallax).
3. **Refine the mask** (`segmentation.py`). The previous mask is warped by the camera motion and blended with the new one. The blend weight rises where the two masks disagree, which removes flicker without making a moving limb lag. A guided filter then snaps the soft edge to real image edges, and a slight dilation keeps a green fringe off the person.
4. **Slow the world** (`timewarp.py`).
   - A world clock tracks how far the background lags behind real time. While the effect is on, the lag grows by `1 − time-scale` seconds every second. On release it shrinks along with the fade-out and hits zero exactly when the effect is off.
   - Recent frames are kept in a buffer, each with a homography that carries it into the current view. Every frame, the camera motion is chained onto every stored frame, the same motion that keeps the trail anchored.
   - To show the world at `t − lag`, the two stored frames around that moment are blended, along their optical flow by default, and warped into the current view.
   - Wherever a person stood in those frames, or the old frames never saw, the live frame shows through instead, so the slowed world has no ghost of the person. The debug view (D) tints that region cyan.
5. **Warp, then extend, the trail** (`trail.py`). The trail is a premultiplied RGBA buffer. Every frame it is warped by the camera motion, so each afterimage stays where it was laid down in the scene and shares the scene's perspective. It also fades with a time-based exponential decay. Next, the current silhouette is stamped in, tinted by a palette color that varies continuously with time.
6. **Fill gaps.** When the person moves farther than a few pixels between frames, the person's own optical flow (computed after aligning the previous frame to the current background) is used to synthesize up to six in-between silhouettes. Their colors are interpolated, so even fast movement leaves one continuous ribbon. If the flow loses track, the code falls back to the silhouette's centroid displacement.
7. **Composite.** The slowed world is graded green, the trail and its bloom are drawn over it, and the untouched live person is placed on top. Everything is scaled by the eased toggle value, so turning the effect on or off is a smooth fade.

## Known limitations

- Only people are segmented, so anything else that moves (shadows, a held phone, a thrown object) belongs to the slowed world. Your shadow lags behind you.
- Things you touch while the world is slowed don't move until it catches up.
- Small, fast objects like a tossed ball move too far between frames for optical flow to follow (more than about 12–15 px per frame at 640 px wide). Their in-betweens fall back to a cross-dissolve. `--time-interp nearest` makes them step crisply instead.
- In `dense` motion mode the slowed world is re-registered with the homography only, so near objects can drift slightly against far ones.

## Tests

```bash
uv run pytest
```

The tests use a synthetic scene with a known camera homography and a known person mask. They check that:

- the camera motion is recovered while the person moves,
- the trail stays anchored to the scene under pan, rotation and zoom,
- fast motion leaves no gaps with in-betweens on (and does leave gaps without them),
- trail colors change continuously,
- the person's pixels are untouched while the background turns green,
- the toggle fades smoothly,
- the video schedule switches the effect at the right timestamps,
- the world clock slows down, fast-forwards back exactly as the fade ends, and overheats at its limit,
- the slowed world stays registered to a moving camera, with no ghost of the person in it,
- flow in-betweens move objects instead of cross-fading them,
- a ball in the background slows down while the person doesn't.
