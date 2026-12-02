# Time bending: the world slows, the person doesn't

## Context

Right now the effect only draws afterimage trails over a green-graded background. In *Edgerunners* the Sandevistan is about time: the wearer moves at full speed while the world slows down. Adding that (1) matches what the effect is about, (2) sets the project apart from the many "Sandevistan effect" filters and templates, which only draw trails, and (3) uses CS180 material (homography chaining, layered compositing, flow-based frame interpolation). The demo moment: toss something, engage, and it hangs in the air while you walk around it.

Decisions made with the user:
- **Catch-up = fast-forward.** On release, the world speeds through the seconds it missed during the fade-out and reaches the present exactly when the effect is fully off.
- **Buffer full = overheat.** A heat bar fills while engaged. At the cap the effect shuts itself off and fast-forwards back, and can't be re-engaged until it has caught up. In video mode, a range that's too long ends early, with a printed warning.

My calls (all overridable by flag):
- Time bending is **on by default**: `--time-scale 0.25`. `--time-scale 1` keeps the old behavior for A/B comparison.
- `--max-lag 4` s, which is about 250 MB at 960 px wide.
- In-between frames are synthesized with optical flow. `nearest` and `blend` are kept for the presentation A/B.

Work happens on a new branch **`time-bend`** off `main`. It doesn't touch the `npacleb-prototype` branch or the untracked `sandevistan/` pycache folder.

## How it works

Every frame the effect still uses the live frame for the person and the trail. Only the **background source** changes, from "the current frame" to "the world at time τ = t − lag, re-rendered from the current camera."

1. **WorldClock** (pure logic) tracks `lag`, how far the world is behind real time.
   - While engaged: `lag += k·(1 − scale)·dt`, where `k` is the eased toggle value. The world therefore slows down smoothly as the effect fades in.
   - On release, the fast-forward: `lag = lag_at_release · k / k_at_release`. Lag shrinks along with the fade-out and is exactly 0 when `k = 0`. World time `t − lag` never runs backwards.
   - Re-engaging mid-catch-up continues from the current lag. `full` is true when `lag ≥ max_lag`; `heat = lag / max_lag`.
2. **WorldBuffer** holds past frames as packed 4-channel uint8 (BGR plus the refined person mask), each with a homography `T` that maps it into the *current* frame. Every frame it applies `T ← motion.H @ T`, the same chained camera motion that already anchors the trail, then appends the new frame with `T = I`, and drops frames older than τ (keeping one before it). With `lag = 0` it holds just one frame.
3. **Render at τ**, for the two frames around τ with fraction `f`. All warps use `BORDER_CONSTANT` with mask = 255, so area the old frame never saw counts as "fill from live".
   - Warp both frames into current coordinates (`warpPerspective`, about 0.2 ms each).
   - `flow`: DIS flow between the two warped frames at `flow_width`, then the same motion-compensated blend pattern as `AfterimageTrail._interpolate` in `trail.py`. `blend`: plain `addWeighted`. `nearest`: one frame.
   - **Ghost removal:** take the union of the person masks, dilate and feather it, then fill those pixels from the *live* frame with `cv2.blendLinear`. Where the past person stood now shows the current background. Where the live person stands, they're composited on top anyway.
   - Measured cost on this Mac at 960×540: about 3–5 ms per frame in total.
4. **Composite:** grade green, add the trail and bloom, then put the live person on top, exactly as now. Only the graded base image is the rendered world frame instead of the live frame.

## Files

- **`src/sandevistan/timewarp.py` (new):** `WorldClock` and `WorldBuffer` as above. DIS uses the `MEDIUM` preset, like `CameraMotionEstimator._person_flow` in `motion.py`. `WorldBuffer` keeps the last ghost mask for the debug view.
- **`src/sandevistan/config.py`:** add `time_scale=0.25`, `max_lag=4.0` and `time_interp="flow"` with docstrings, plus `TIME_INTERP = ("flow", "blend", "nearest")` next to `MOTION_MODES`.
- **`src/sandevistan/effect.py`:**
  - In `__init__`, add `clock`, `world`, `world_frame`, `overheated` and `_requested` (= `start_active`).
  - `toggle_effect()` flips `_requested` and is ignored while overheated. `set_active()` sets `_requested`.
  - In `process()`:
    - Clear the overheat latch when `lag == 0` and nothing is requested.
    - Then `toggle.set(_requested and not overheated)` and `toggle.update(dt)`.
    - Run segmentation, motion and the mask as now.
    - Update the clock. If it is full while active, overheat: latch on, set `_requested = False`, switch the toggle off.
    - If `time_scale < 1` or `lag > 0`, push to the buffer and trim it.
    - Use `world_frame = world.render(τ, frame)` when `lag > 1e-3`, else the frame itself.
    - Add a `time` entry to the per-frame timings.
  - `composite(..., bg_src)` grades and blends `bg_src` instead of the frame. The person still comes from the live frame.
  - `_reset_for_size` also resets the clock and the buffer.
  - `render_debug` tints the ghost-fill region cyan.
  - Fast path: with `time_scale >= 1` and `lag == 0`, nothing is pushed, so the pipeline is identical to today.
  - Latch behavior: in video mode the schedule keeps re-requesting, so the latch holds until the range ends. In live mode Space works again once the world has caught up.
- **`src/sandevistan/live.py`:**
  - The `T` key cycles the world speed through 0.25 → 0.1 → 0 (freeze) → 1 (normal speed). At 1 the lag stops growing but still catches up on release.
  - The HUD gains `world 0.25x  lag 1.8s`, a heat bar, and an `OVERHEAT` label while latched. Add `T` to `HELP`.
- **`src/sandevistan/cli.py`:** add `--time-scale` (0–1), `--max-lag SEC` (> 0) and `--time-interp {flow,blend,nearest}` to `_effect_args`, and wire them in `_config`.
- **`src/sandevistan/video.py`:** print a one-line warning when an overheat starts (time, plus "shorten the range or raise --max-lag"). Show the lag in the progress line.
- **`README.md`:**
  - New "Time dilation" section: what it does, the flags, the `T` key, heat/overheat, and memory (≈ W·H·4 bytes × fps × max-lag).
  - New "Slow the world" step in "How it works".
  - Known limitations: shadows and held objects stay in the slow world (your shadow lags behind you), things you touch don't move until the world catches up, and `dense` motion mode uses only the homography for the slowed world.
- **`docs/superpowers/specs/2026-12-01-time-bend-design.md`:** this plan, committed as the design record, which also helps the "creative process" story.

## Steps

Write the tests first for each step, then commit. Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Nothing gets pushed.

1. `git checkout -b time-bend`. Save the design doc and commit it.
2. `WorldClock` and its tests:
   - Lag grows at (1 − scale)/s.
   - `scale = 1` never lags.
   - With a real `SmoothToggle(0.45)`, lag reaches 0 exactly when the toggle goes idle.
   - `t − lag` never decreases.
   - Re-engaging mid-catch-up doesn't jump.
   - `full` and `heat` report correctly.
3. `WorldBuffer` and its tests, using `tests/synthetic.py` `Scene`:
   - **Timing:** frames filled with their index give the right value or blend at τ.
   - **Registration:** camera pans, rotates and zooms over a static world, frames are pushed with the true H, and the frame rendered 3 frames back matches the current frame in the interior (< 0.25× the error without registration).
   - **Ghost:** where the past person stood but the live one doesn't, the output equals the live background.
   - **Flow beats blend:** a textured square moves 24 px, and at f = 0.5 flow matches the halfway render better than blend does.
4. Effect integration, overheat and `config.py` fields. Tests:
   - **Slowed object:** a ball moving 6 px/frame next to a standing person, with scale 0.25. Its centroid in `eff.world_frame` sits near its position at world time, clearly short of its live position.
   - **Overheat:** with `max_lag = 0.5` and scale 0, the latch trips, the toggle goes off, and lag returns to 0. `set_active(True)` is ignored until a `set_active(False)` comes in and the world has caught up.
   - **Unchanged behavior:** all 26 existing tests still pass with time bending on by default. I checked this against the code: they test the trail buffer, a repeated static frame, and frames after the fade, when lag is back to 0. If any fail, investigate rather than turn the feature off for them.
5. CLI flags, live keys and HUD, the video warning, and the README. Commit.

## Verification

- `uv run pytest`: all old and new tests pass.
- **End-to-end on synthetic footage.** A throwaway script in the scratchpad renders a `Scene` clip through `process_video` with `OracleSegmenter`, with a camera pan, a moving ball and a walking person, using `--ranges` for one short range and one long one that overheats. It then pulls frames into a contact-sheet PNG, which I'll look at. Checks:
  - The ball slows down.
  - No ghost person in the slowed world.
  - The background stays registered while the camera pans.
  - The fast-forward on release.
  - The overheat warning on the long range.
- **Timing:** read `effect.timings["time"]` at 960 px wide. The target is under 6 ms.
- **What you'll need to check yourself**, since I can't use your camera:
  - Live: `uv run sandevistan`, press Space, toss something, and press `T` to cycle speeds.
  - A real clip: `uv run sandevistan video clip.mp4 --ranges "1-3"`, plus `--time-interp nearest` for the A/B.
