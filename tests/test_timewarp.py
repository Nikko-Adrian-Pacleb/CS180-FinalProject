import cv2
import numpy as np
import pytest

from sandevistan.config import EffectConfig
from sandevistan.effect import SandevistanEffect, render_debug
from sandevistan.timeline import SmoothToggle
from sandevistan.timewarp import WorldBuffer, WorldClock
from synthetic import OracleSegmenter, Scene

DT = 1 / 30
I3 = np.eye(3)


def _drive(clock, toggle, seconds, t0=0.0, log=None):
    """Run the toggle and clock together for ``seconds``. Returns the end time."""
    t = t0
    for _ in range(round(seconds / DT)):
        k = toggle.update(DT)
        lag = clock.update(DT, k, toggle.active)
        t += DT
        if log is not None:
            log.append((t, lag, toggle.idle))
    return t


# ------------------------------------------------------------------ WorldClock
def test_lag_grows_at_one_minus_scale_while_engaged():
    clock = WorldClock(scale=0.25, max_lag=10.0)
    for _ in range(60):
        clock.update(DT, 1.0, True)
    assert clock.lag == pytest.approx(0.75 * 2.0)


def test_world_eases_into_slow_motion_with_the_fade():
    clock = WorldClock(scale=0.25, max_lag=10.0)
    clock.update(0.1, 0.5, True)  # half engaged: the world slows half as much
    assert clock.lag == pytest.approx(0.5 * 0.75 * 0.1)


def test_scale_one_never_lags():
    clock = WorldClock(scale=1.0, max_lag=10.0)
    for _ in range(60):
        clock.update(DT, 1.0, True)
    assert clock.lag == 0.0


def test_release_fast_forwards_to_the_present_exactly_when_the_fade_ends():
    toggle, clock = SmoothToggle(0.45), WorldClock(scale=0.25, max_lag=10.0)
    toggle.set(True)
    log = []
    t = _drive(clock, toggle, 2.0, log=log)
    assert clock.lag > 1.0
    toggle.set(False)
    _drive(clock, toggle, 1.0, t0=t, log=log)

    release = log[60:]
    lags = [lag for _, lag, _ in release]
    assert all(b <= a for a, b in zip(lags, lags[1:]))  # catches up steadily
    idle_at = next(i for i, (_, _, idle) in enumerate(release) if idle)
    assert lags[idle_at] == 0.0 and lags[idle_at - 1] > 0.0  # ...and lands exactly as the fade ends

    world = [t - lag for t, lag, _ in log]
    assert all(b >= a - 1e-12 for a, b in zip(world, world[1:]))  # world time never runs backwards


def test_reengaging_mid_catch_up_continues_without_a_jump():
    toggle, clock = SmoothToggle(0.45), WorldClock(scale=0.25, max_lag=10.0)
    toggle.set(True)
    t = _drive(clock, toggle, 2.0)
    toggle.set(False)
    t = _drive(clock, toggle, 0.15, t0=t)  # part-way through the fast-forward
    before = clock.lag
    assert 0.0 < before < 1.5

    toggle.set(True)
    after = clock.update(DT, toggle.update(DT), toggle.active)
    assert abs(after - before) < 0.03
    _drive(clock, toggle, 1.0, t0=t)
    assert clock.lag > before  # slowing down again from where it was


def test_full_and_heat():
    clock = WorldClock(scale=0.0, max_lag=0.5)  # frozen world: lag grows 1 s per second
    for _ in range(12):
        clock.update(DT, 1.0, True)
    assert not clock.full and clock.heat == pytest.approx(0.8)
    for _ in range(6):
        clock.update(DT, 1.0, True)
    assert clock.full and clock.lag == pytest.approx(0.5) and clock.heat == 1.0


# ----------------------------------------------------------------- WorldBuffer
def _flat(value, shape=(90, 160)):
    return np.full((*shape, 3), value, np.uint8)


def _no_person(shape=(90, 160)):
    return np.zeros(shape, np.float32)


@pytest.mark.parametrize(
    "interp,frame_pos,expected",
    [("nearest", 2.4, 20), ("nearest", 2.6, 30), ("blend", 2.25, 22.5), ("flow", 2.25, 22.5)],
)
def test_buffer_shows_the_world_at_the_requested_time(interp, frame_pos, expected):
    buf = WorldBuffer(interp)
    for i in range(6):
        buf.push(_flat(10 * i), _no_person(), I3, i * DT)
    out = buf.render(frame_pos * DT, _flat(200))
    assert np.abs(out.astype(float) - expected).max() <= 1.0


def test_trim_keeps_only_what_the_world_still_needs():
    buf = WorldBuffer()
    for i in range(10):
        buf.push(_flat(i), _no_person(), I3, i * DT)
    buf.trim(6.5 * DT)
    assert len(buf) == 4  # frames 6-9: 6 is still needed to render 6.5
    buf.trim(9 * DT)
    assert len(buf) == 1


@pytest.mark.parametrize("interp", ["nearest", "blend", "flow"])
def test_slowed_world_lines_up_with_the_moving_camera(interp):
    sc = Scene()
    cams = [sc.cam(tx=4 * k, ty=-2 * k, rot_deg=0.15 * k, zoom=1 + 0.004 * k) for k in range(13)]
    frames = [sc.render(c, None)[0] for c in cams]
    buf = WorldBuffer(interp)
    for k, f in enumerate(frames):
        H = cams[k] @ np.linalg.inv(cams[k - 1]) if k else I3
        buf.push(f, _no_person((sc.h, sc.w)), H, k * DT)

    out = buf.render(9.5 * DT, frames[12])  # the (static) world ~3 frames ago, seen from today's camera
    b = 30
    err = np.abs(out.astype(float) - frames[12].astype(float))[b:-b, b:-b].mean()
    unregistered = np.abs(frames[9].astype(float) - frames[12].astype(float))[b:-b, b:-b].mean()
    assert err < 0.25 * unregistered


def test_past_person_is_replaced_by_the_live_background():
    sc = Scene()
    ox, oy = sc.offset
    shots = [sc.render(sc.cam(), (ox + 150 + 12 * k, oy + 190)) for k in range(9)]
    buf = WorldBuffer()
    for k, (f, m) in enumerate(shots):
        buf.push(f, m, I3, k * DT)
    live, live_mask = shots[8]
    out = buf.render(3 * DT, live)

    past_frame, past_mask = shots[3]
    region = (past_mask > 0.5) & (live_mask < 0.01)  # where they were, but aren't any more
    assert region.sum() > 500
    assert np.abs(out[region].astype(float) - live[region].astype(float)).mean() < 2
    # Sensitivity: the raw past frame there shows the person, not the background.
    assert np.abs(past_frame[region].astype(float) - live[region].astype(float)).mean() > 20


def _textured_square(bg, x, y=150, s=60):
    tex = cv2.resize(np.random.default_rng(3).integers(0, 255, (s // 5, s // 5, 3), dtype=np.uint8), (s, s),
                     interpolation=cv2.INTER_CUBIC)
    M = np.float32([[1, 0, x], [0, 1, y]])
    h, w = bg.shape[:2]
    m = cv2.warpAffine(np.ones((s, s), np.float32), M, (w, h))[..., None]
    return (bg * (1 - m) + cv2.warpAffine(tex, M, (w, h)) * m).astype(np.uint8)


def test_flow_in_betweens_move_things_instead_of_cross_fading():
    sc = Scene()
    bg, _ = sc.render(sc.cam(), None)
    a, b, halfway = (_textured_square(bg, x) for x in (200, 208, 204))
    roi = (slice(140, 220), slice(190, 278))
    errs = {}
    for interp in ("flow", "blend"):
        buf = WorldBuffer(interp)
        buf.push(a, _no_person((sc.h, sc.w)), I3, 0.0)
        buf.push(b, _no_person((sc.h, sc.w)), I3, DT)
        out = buf.render(0.5 * DT, b)
        errs[interp] = np.abs(out[roi].astype(float) - halfway[roi].astype(float)).mean()
    assert errs["flow"] < 0.5 * errs["blend"], errs


# ------------------------------------------------------- the effect, time-bent
def _ball(frame, x, y, r=10):
    """A black ball: high contrast against the (fairly bright) synthetic background."""
    out = frame.copy()
    cv2.circle(out, (int(round(x)), int(round(y))), r, (0, 0, 0), -1, cv2.LINE_AA)
    return out


def test_world_slows_down_but_the_person_does_not():
    sc = Scene()
    ox, oy = sc.offset
    still, still_mask = sc.render(sc.cam(), (ox + 480, oy + 200))  # someone standing on the right
    seg = OracleSegmenter()
    seg.next_mask = still_mask
    eff = SandevistanEffect(EffectConfig(transition=0.0, time_scale=0.25, glow_strength=0.0), seg, start_active=True)
    ref = SandevistanEffect(EffectConfig(transition=0.0, time_scale=1.0, glow_strength=0.0), seg, start_active=True)
    by = 100
    for k in range(24):  # a ball flies left to right at 6 px per frame
        frame = _ball(still, 60 + 6 * k, by)
        out = eff.process(frame, k * DT, DT)
        out_ref = ref.process(frame, k * DT, DT)

    # 24 frames at quarter speed: the world has only advanced ~5 frames.
    world_x = 60 + 6 * 5
    moved = np.abs(eff.world_frame.astype(int) - still.astype(int)).max(axis=2)[by - 12:by + 13] > 80
    assert abs(np.nonzero(moved)[1].mean() - world_x) < 3
    # The composite shows the slowed ball, where the normal effect shows plain background.
    win = (slice(by - 6, by + 7), slice(world_x - 6, world_x + 7), 1)
    assert np.abs(out[win].astype(float) - out_ref[win].astype(float)).mean() > 40


def test_time_scale_one_leaves_the_background_live():
    sc = Scene()
    ox, oy = sc.offset
    seg = OracleSegmenter()
    eff = SandevistanEffect(EffectConfig(transition=0.0, time_scale=1.0), seg, start_active=True)
    for k in range(5):
        f, m = sc.render(sc.cam(tx=3 * k), (ox + 200 + 9 * k, oy + 190))
        seg.queue.append(m)
        eff.process(f, k * DT, DT)
        assert eff.world_frame is f
    assert len(eff.world) == 0 and eff.clock.lag == 0.0


def _still_scene():
    sc = Scene()
    ox, oy = sc.offset
    f, m = sc.render(sc.cam(), (ox + 300, oy + 190))
    seg = OracleSegmenter()
    seg.next_mask = m
    return f, seg


def test_overheat_shuts_the_effect_off_until_the_schedule_lets_go():
    f, seg = _still_scene()
    eff = SandevistanEffect(EffectConfig(transition=0.1, time_scale=0.0, max_lag=0.5), seg)
    frame_no = iter(range(1000))

    def step(active):
        eff.set_active(active)  # what video mode does every frame
        eff.process(f, next(frame_no) * DT, DT)

    for _ in range(30):  # asked for 1 s, but a frozen world hits 0.5 s of lag after ~0.55 s
        step(True)
    assert eff.overheated and not eff.toggle.active and eff.clock.lag == 0.0
    step(True)  # the schedule still asks for it: stays off
    assert not eff.toggle.active
    step(False)  # the range is over, so the latch lets go
    assert not eff.overheated
    step(True)
    assert eff.toggle.active


def test_overheat_cools_down_before_space_works_again():
    f, seg = _still_scene()
    eff = SandevistanEffect(EffectConfig(transition=0.3, time_scale=0.0, max_lag=0.5), seg)
    frame_no = iter(range(1000))

    def step():
        eff.process(f, next(frame_no) * DT, DT)

    eff.toggle_effect()  # Space
    for _ in range(60):
        step()
        if eff.overheated:
            break
    assert eff.overheated
    step()
    assert eff.clock.lag > 0.0  # still fast-forwarding back
    eff.toggle_effect()  # Space while cooling down: ignored
    step()
    assert not eff.toggle.active
    for _ in range(15):
        step()
    assert eff.clock.lag == 0.0 and not eff.overheated
    eff.toggle_effect()
    step()
    assert eff.toggle.active


def test_debug_view_marks_where_the_live_frame_fills_the_slowed_world():
    sc = Scene()
    ox, oy = sc.offset
    seg = OracleSegmenter()
    eff = SandevistanEffect(EffectConfig(transition=0.0, time_scale=0.25), seg, start_active=True)
    for k in range(12):
        f, m = sc.render(sc.cam(), (ox + 150 + 12 * k, oy + 190))
        seg.queue.append(m)
        out = eff.process(f, k * DT, DT)
    region = (eff.world.ghost > 0.9) & (eff.mask < 0.01)  # filled from live, but not the live person
    assert region.sum() > 200
    d = render_debug(out, eff)[region].astype(float) - out[region].astype(float)
    assert d[:, 0].mean() > 30 and d[:, 2].mean() <= 0  # tinted cyan
