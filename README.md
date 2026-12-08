# Sandevistan

A real-time afterimage effect in the style of the Sandevistan from *Cyberpunk: Edgerunners*. The app cuts the person out of a live camera feed or a recorded video and leaves a trail of colorful afterimages behind them as they move. While the effect is on, everything except the person is graded neon green.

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

### Scenes with several people

By default every person in the frame gets the effect. To give it to one person only, and treat everyone else as part of the background:

```bash
uv run sandevistan video clip.mp4 --ranges "2-6" --pick
```

A window opens at the moment the effect first turns on. Each separate person is outlined. Click the person or people who should get the effect, then press Enter. Before the frame you pick on, everyone is background. If you press Enter with nobody chosen, nobody gets the effect: every person is treated as background (`--nobody` does the same without the window). Use `,` and `.` or the slider to change frames. People who are touching show up as a single shape, so choose a frame where they're apart. The terminal then prints flags such as `--target 0.35,0.71 --select-at 2.000`. Pass those instead of `--pick` to repeat the same choice without the window.

In live mode, click a person to choose them, Shift+click to add another person, and right-click to go back to everyone.

The mask itself is never changed. Each separate blob in it either gets the effect or becomes background. The chosen person is followed by carrying the labels from one frame to the next along optical flow. When people overlap they form one blob, and that blob gets the effect as a whole until they separate. After they separate, the piece whose colors best match the chosen person gets them back. These colors are learned while the people are apart. No face or pose detection is involved, so this also works when someone is seen from behind (`src/sandevistan/people.py`).

## Tuning

Live and video modes take the same flags:

| Flag | Default | Meaning |
|------|---------|---------|
| `--trail SEC` | 0.30 | Trail half-life. Higher values give a longer trail. |
| `--echo-every SEC` | 0 | Time between afterimages. 0 gives a continuous ribbon that fades. A value above 0 gives the anime look: separate copies that don't fade, spaced farther apart when the person moves faster. |
| `--echoes N` | 8 | Number of afterimages kept with `--echo-every`. When a new copy appears, the oldest one disappears. |
| `--trail-right SPEED` | 0 | Afterimages drift right at SPEED frame widths per second, or left if negative. This gives the look of a camera travelling along with the person, such as someone standing on a moving vehicle, while the afterimages stay with the ground rushing past. |
| `--opacity` | 0.75 | Opacity of each afterimage |
| `--palette` | edgerunners | `edgerunners`, `rainbow` or `cyber` |
| `--hue-speed` | 0.9 | Palette cycles per second |
| `--transition SEC` | 0.45 | Fade time when the effect turns on or off |
| `--motion` | homography | How the trail follows camera motion (see below) |
| `--green` / `--glow` | 1.0 / 0.3 | Strength of the background grade and of the trail bloom |
| `--bg-brightness` / `--echo-brightness` | 0.7 / 0.75 | Brightness of the green background and of the afterimages. 1 is full neon. |
| `--no-interpolate` | | Turns off in-between afterimages |

## How it works

Each frame goes through these steps, in `src/sandevistan/effect.py`:

1. **Segment** the person with MediaPipe's ImageSegmenter in synchronous VIDEO mode. Because it is synchronous, the mask always belongs to the exact frame it is composited onto, so the mask doesn't lag the person.
2. **Estimate camera motion** (`motion.py`). Lucas–Kanade optical flow tracks corners on the background only, with the person masked out and a forward/backward consistency check. RANSAC fits those tracks to a full 3×3 homography. `dense` mode adds a smoothed residual from DIS dense optical flow, so parts of the scene at different depths can move differently (parallax).
3. **Refine the mask** (`segmentation.py`). The previous mask is warped by the camera motion and blended with the new one. The blend weight rises where the two masks disagree, which removes flicker without making a moving limb lag. A guided filter then snaps the soft edge to real image edges, and a slight dilation keeps a green fringe off the person.
4. **Warp, then extend, the trail** (`trail.py`). The trail is a premultiplied RGBA buffer. Every frame it is warped by the camera motion, so each afterimage stays where it was laid down in the scene and shares the scene's perspective. It also fades with a time-based exponential decay. Next, the current silhouette is stamped in, tinted by a palette color that varies continuously with time.
5. **Fill gaps.** When the person moves farther than a few pixels between frames, the person's own optical flow (computed after aligning the previous frame to the current background) is used to synthesize up to six in-between silhouettes. Their colors are interpolated, so even fast movement leaves one continuous ribbon. If the flow loses track, the code falls back to the silhouette's centroid displacement.
6. **Composite.** The background is graded green, the trail and its bloom are drawn over it, and the untouched person is placed on top. Everything is scaled by the eased toggle value, so turning the effect on or off is a smooth fade.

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
- the video schedule switches the effect at the right timestamps.
