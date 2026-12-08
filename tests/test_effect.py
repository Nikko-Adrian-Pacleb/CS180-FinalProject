import cv2
import numpy as np
import pytest

from sandevistan.config import EffectConfig
from sandevistan.effect import SandevistanEffect
from sandevistan.motion import CameraMotionEstimator
from synthetic import OracleSegmenter, Scene

DT = 1 / 30


def _grid_error(H_est, H_true, w, h):
    xs, ys = np.meshgrid(np.linspace(20, w - 20, 12), np.linspace(20, h - 20, 8))
    pts = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32).reshape(-1, 1, 2)
    a = cv2.perspectiveTransform(pts, H_est)
    b = cv2.perspectiveTransform(pts, H_true)
    return float(np.linalg.norm(a - b, axis=2).mean())


@pytest.mark.parametrize(
    "cam_kw",
    [dict(tx=9, ty=-4), dict(tx=3, rot_deg=1.5), dict(zoom=1.04), dict(tx=4, persp=4e-5)],
)
def test_camera_homography_recovered_despite_moving_person(cam_kw):
    sc = Scene()
    c0, c1 = sc.cam(), sc.cam(**cam_kw)
    # The person moves a lot between the frames; that must not bias the camera estimate.
    f0, m0 = sc.render(c0, (sc.offset[0] + 260, sc.offset[1] + 180))
    f1, m1 = sc.render(c1, (sc.offset[0] + 330, sc.offset[1] + 170))
    est = CameraMotionEstimator("homography")
    est.estimate(f0, m0)
    mo = est.estimate(f1, m1)
    H_true = c1 @ np.linalg.inv(c0)
    assert mo.inliers > 50
    assert _grid_error(mo.H, H_true, sc.w, sc.h) < 0.35


def test_dense_mode_warp_matches_true_motion():
    sc = Scene()
    c0, c1 = sc.cam(), sc.cam(tx=7, ty=3, rot_deg=0.8)
    f0, m0 = sc.render(c0, None)
    f1, m1 = sc.render(c1, None)
    est = CameraMotionEstimator("dense")
    est.estimate(f0, m0)
    mo = est.estimate(f1, m1)
    assert mo.backward_map is not None
    warped = mo.warp(f0.astype(np.float32))
    border = 30
    err = np.abs(warped - f1.astype(np.float32))[border:-border, border:-border].mean()
    ident = np.abs(f0.astype(np.float32) - f1.astype(np.float32))[border:-border, border:-border].mean()
    assert err < 0.25 * ident


def _run(effect, seg, frames, t0=0.0):
    out = None
    for i, (f, m) in enumerate(frames):
        seg.queue.append(m)
        out = effect.process(f, t0 + i * DT, DT)
    return out


def _engaged_effect(cfg=None):
    cfg = cfg or EffectConfig(transition=0.0, trail_half_life=10.0, glow_strength=0.0)
    seg = OracleSegmenter()
    eff = SandevistanEffect(cfg, seg, start_active=True)
    return eff, seg


def test_trail_stays_anchored_to_scene_while_camera_moves():
    sc = Scene()
    eff, seg = _engaged_effect()
    ox, oy = sc.offset
    # Person walks across while the camera is still, depositing a trail...
    frames = [sc.render(sc.cam(), (ox + 150 + 8 * i, oy + 190)) for i in range(12)]
    # ...then leaves, and the camera pans/rotates/zooms.
    moves = [dict(tx=6 * j, ty=-3 * j, rot_deg=0.3 * j, zoom=1 + 0.006 * j) for j in range(1, 11)]
    _run(eff, seg, frames)
    cover_before = eff.trail.buf[..., 3].copy()
    seg_frames = [sc.render(sc.cam(**kw), None) for kw in moves]
    _run(eff, seg, seg_frames, t0=12 * DT)

    # Where the trail *should* be: the deposited coverage carried by the true camera motion.
    H_true = sc.cam(**moves[-1]) @ np.linalg.inv(sc.cam())
    expected = cv2.warpPerspective(cover_before, H_true, (sc.w, sc.h))
    actual = eff.trail.buf[..., 3]
    norm = actual / actual.max()
    exp_n = expected / expected.max()
    iou = np.minimum(norm, exp_n).sum() / np.maximum(norm, exp_n).sum()
    assert iou > 0.9

    # And it really did move: compared to not compensating at all.
    iou_static = np.minimum(norm, cover_before / cover_before.max()).sum() / np.maximum(
        norm, cover_before / cover_before.max()).sum()
    assert iou_static < 0.5


def _coverage_along_path(cfg):
    sc = Scene()
    eff, seg = _engaged_effect(cfg)
    ox, oy = sc.offset
    xs = [ox + 120 + 55 * i for i in range(7)]  # 55 px/frame, wider than the person (44 px)
    _run(eff, seg, [sc.render(sc.cam(), (x, oy + 190)) for x in xs])
    cover = eff.trail.buf[..., 3]
    row = cover[190, int(xs[0] - ox):int(xs[-1] - ox)]
    return row


def test_fast_motion_leaves_no_gaps_with_inbetweens():
    cfg = EffectConfig(transition=0.0, trail_half_life=10.0, glow_strength=0.0)
    row = _coverage_along_path(cfg)
    assert row.min() > 0.35, row.min()


def test_fast_motion_gaps_without_inbetweens():
    cfg = EffectConfig(transition=0.0, trail_half_life=10.0, glow_strength=0.0, interpolate=False)
    row = _coverage_along_path(cfg)
    assert row.min() < 0.05  # proves the test above is sensitive to gaps


def test_trail_colors_change_smoothly_along_path():
    sc = Scene()
    cfg = EffectConfig(transition=0.0, trail_half_life=10.0, glow_strength=0.0, rim_strength=0.0, hue_speed=1.0)
    eff, seg = _engaged_effect(cfg)
    ox, oy = sc.offset
    xs = [ox + 120 + 40 * i for i in range(9)]
    _run(eff, seg, [sc.render(sc.cam(), (x, oy + 190)) for x in xs])
    buf = eff.trail.buf
    y = 160  # a stripe-free-ish row through the body: compare unpremultiplied hue
    col = buf[y, int(xs[0] - ox):int(xs[-1] - ox), :3] / np.maximum(buf[y, int(xs[0] - ox):int(xs[-1] - ox), 3:], 1e-3)
    chroma = col / np.maximum(col.sum(1, keepdims=True), 1e-3)
    jumps = np.abs(np.diff(chroma, axis=0)).max()
    assert jumps < 0.12


def test_background_green_person_untouched_and_toggle_fades():
    sc = Scene()
    cfg = EffectConfig(transition=0.3)
    seg = OracleSegmenter()
    eff = SandevistanEffect(cfg, seg)
    ox, oy = sc.offset
    f, m = sc.render(sc.cam(), (ox + 300, oy + 190))
    seg.next_mask = m

    out = eff.process(f, 0, DT)
    assert np.array_equal(out, f)  # off: untouched

    eff.toggle_effect()
    greens = []
    for i in range(1, 15):
        out = eff.process(f, i * DT, DT)
        bgm = eff.mask < 0.01
        o = out[bgm].astype(float)
        greens.append(o[:, 1].mean() - 0.5 * (o[:, 0].mean() + o[:, 2].mean()))
    assert all(b >= a - 0.5 for a, b in zip(greens, greens[1:]))  # fades in smoothly
    o = out[eff.mask < 0.01].astype(float)
    assert o[:, 1].mean() > 2 * o[:, 2].mean() and o[:, 1].mean() > 2 * o[:, 0].mean()

    core = cv2.erode((m > 0.99).astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    assert np.abs(out[core].astype(int) - f[core].astype(int)).max() <= 1

    eff.toggle_effect()
    for i in range(15, 30):
        out = eff.process(f, i * DT, DT)
    assert np.array_equal(out, f) and eff.trail.buf is None


def test_live_overlays_render():
    from sandevistan.effect import render_debug
    from sandevistan.live import _draw_hud

    sc = Scene()
    eff, seg = _engaged_effect()
    ox, oy = sc.offset
    out = _run(eff, seg, [sc.render(sc.cam(tx=3 * i), (ox + 150 + 9 * i, oy + 190)) for i in range(4)])
    view = render_debug(out, eff)
    _draw_hud(view, eff, 30.0)
    assert view.shape == out.shape and not np.array_equal(view, out)


def test_echo_every_leaves_separate_evenly_spaced_copies():
    sc = Scene()
    cfg = EffectConfig(transition=0.0, trail_half_life=10.0, glow_strength=0.0, echo_every=4 * DT)
    eff, seg = _engaged_effect(cfg)
    ox, oy = sc.offset
    xs = [ox + 100 + 20 * i for i in range(17)]  # 20 px/frame -> a copy every 80 px (person is 44 px wide)
    _run(eff, seg, [sc.render(sc.cam(), (x, oy + 190)) for x in xs])
    row = eff.trail.buf[190, :, 3]
    on = row > 0.3
    starts = np.flatnonzero(on[1:] & ~on[:-1]) + 1
    assert len(starts) == 5  # frames 0, 4, 8, 12, 16
    assert np.allclose(np.diff(starts), 80, atol=2)


def test_echoes_dont_fade_and_only_the_newest_are_kept():
    sc = Scene()
    cfg = EffectConfig(transition=0.0, trail_half_life=0.05, glow_strength=0.0, echo_every=4 * DT, echo_count=3)
    eff, seg = _engaged_effect(cfg)
    ox, oy = sc.offset
    xs = [ox + 100 + 20 * i for i in range(17)]  # copies at frames 0, 4, 8, 12, 16 -> keep 8, 12, 16
    _run(eff, seg, [sc.render(sc.cam(), (x, oy + 190)) for x in xs])
    assert len(eff.trail.echoes) == 3
    row = eff.trail.buf[190, :, 3]
    on = row > 0.3
    starts = np.flatnonzero(on[1:] & ~on[:-1]) + 1
    assert len(starts) == 3 and abs(starts[0] - (100 + 20 * 8 - 22)) <= 3  # oldest kept is frame 8's
    # Not fading: a tiny half-life is ignored, every copy is at full opacity.
    peaks = [row[s + 5:s + 30].max() for s in starts]
    assert min(peaks) > 0.7 and max(peaks) - min(peaks) < 0.02


def test_echoes_stay_anchored_to_scene_while_camera_moves():
    sc = Scene()
    cfg = EffectConfig(transition=0.0, glow_strength=0.0, echo_every=DT, echo_count=4)
    eff, seg = _engaged_effect(cfg)
    ox, oy = sc.offset
    frames = [sc.render(sc.cam(), (ox + 150 + 30 * i, oy + 190)) for i in range(4)]
    _run(eff, seg, frames)
    before = eff.trail.buf[..., 3].copy()
    moves = [dict(tx=6 * j, ty=-3 * j, rot_deg=0.3 * j) for j in range(1, 8)]
    _run(eff, seg, [sc.render(sc.cam(**kw), None) for kw in moves], t0=4 * DT)
    H_true = sc.cam(**moves[-1]) @ np.linalg.inv(sc.cam())
    expected = cv2.warpPerspective(before, H_true, (sc.w, sc.h))
    actual = eff.trail.buf[..., 3]
    iou = np.minimum(actual, expected).sum() / np.maximum(actual, expected).sum()
    assert iou > 0.85 and len(eff.trail.echoes) == 4


def test_trail_right_moves_echoes_of_a_still_person_at_constant_speed():
    sc = Scene()
    cfg = EffectConfig(transition=0.0, glow_strength=0.0, echo_every=5 * DT, echo_count=10, trail_right=0.25)
    eff, seg = _engaged_effect(cfg)
    ox, oy = sc.offset
    _run(eff, seg, [sc.render(sc.cam(), (ox + 150, oy + 190))] * 21)  # standing still for 20 frames
    # Echoes from frames 0, 5, 10, 15, 20 have moved right by 0.25 * 640 px/s for 20, 15, 10, 5, 0 frames.
    xs = sorted(e.H[0, 2] for e in eff.trail.echoes)
    step = 0.25 * sc.w * 5 * DT
    assert len(xs) == 5 and np.allclose(np.diff(xs), step, atol=0.01)


def test_trail_right_moves_the_ribbon_without_blurring_it():
    sc = Scene()
    cfg = EffectConfig(transition=0.0, glow_strength=0.0, trail_half_life=10.0, trail_right=0.3)
    eff, seg = _engaged_effect(cfg)
    ox, oy = sc.offset
    f, m = sc.render(sc.cam(), (ox + 150, oy + 190))
    _run(eff, seg, [(f, m)] * 16)
    row = eff.trail.buf[190, :, 3]
    covered = np.flatnonzero(row > 0.3)
    drift = 0.3 * sc.w * 15 * DT  # the oldest copy has moved 96 px right
    assert covered.max() > 150 + 22 + drift - 4
    assert covered.min() < 150  # the newest copy is still where the person stands
    assert eff.trail.buf[..., 3].max() > 0.7  # whole-pixel shifts: no smearing


def test_cli_trail_right():
    from sandevistan.cli import _config, build_parser

    assert _config(build_parser().parse_args(["video", "x.mp4", "--always", "--trail-right", "0.4"])).trail_right == 0.4
