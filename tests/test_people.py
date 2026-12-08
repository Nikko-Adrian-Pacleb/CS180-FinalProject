import cv2
import numpy as np
import pytest

from sandevistan.config import EffectConfig
from sandevistan.effect import SandevistanEffect
from sandevistan.people import PersonTracker, Selection, _shrink, _work_size, anchor_point, blob_at, person_blobs
from synthetic import OracleSegmenter, Scene, render_people

DT = 1 / 30
FPS = 30


def _centroid(m):
    mom = cv2.moments(m.astype(np.float32))
    return float(mom["m10"] / mom["m00"]), float(mom["m01"] / mom["m00"])


def _core(m, r=4):
    return cv2.erode((m > 0.99).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(bool)


def _check(sel, a, b, union, where=""):
    """Apart: only the chosen person (a). Touching: their shared blob as a whole."""
    ca, cb = _core(a), _core(b)
    ws = _work_size(union.shape[1], union.shape[0], 320)
    _, blobs = person_blobs(_shrink(union, ws))
    sx = ws[0] / union.shape[1]
    ka, kb = (blobs[int(y * sx), int(x * sx)] if m.sum() > 50 else -1
              for m in (a, b) for x, y in [anchor_point(m)])
    if ka == kb and ka > 0:  # in one blob (as the tracker sees it): they're touching
        assert sel[union > 0.99].mean() > 0.95, (where, "merged blob should get the effect")
        return
    if ca.sum() > 300:
        assert sel[ca].mean() > 0.95, (where, sel[ca].mean())
    if cb.sum() > 300:
        assert sel[cb].mean() < 0.05, (where, sel[cb].mean())


def _crossing(sc, n=26):
    """A walks right, B walks left *in front of* A; the camera pans."""
    ox, oy = sc.offset
    for i in range(n):
        cam = sc.cam(tx=2.5 * i, ty=-0.5 * i)
        yield i, cam, render_people(sc, cam, [(ox + 180 + 9 * i, oy + 200), (ox + 460 - 9 * i, oy + 210)])


def test_blobs_and_points():
    sc = Scene()
    ox, oy = sc.offset
    _, union, (a, b) = render_people(sc, sc.cam(), [(ox + 200, oy + 200), (ox + 400, oy + 200)])
    n, blobs = person_blobs(union)
    assert n == 3
    assert blob_at(blobs, *_centroid(a), reach=5) != blob_at(blobs, *_centroid(b), reach=5)
    assert blob_at(blobs, 300, 40, reach=5) is None
    x, y = anchor_point(b)
    assert b[int(y), int(x)] > 0.5


@pytest.mark.parametrize("chosen", [0, 1])
def test_follows_chosen_person_through_crossing(chosen):
    """Either person: the one passing behind or the one passing in front."""
    sc = Scene()
    tr = PersonTracker()
    for i, cam, (frame, union, masks) in _crossing(sc):
        if i == 0:
            tr.select([_centroid(masks[chosen])])
        sel = union * tr.update(frame, union)
        _check(sel, masks[chosen], masks[1 - chosen], union, i)
    assert tr.visible


@pytest.mark.parametrize("swap", [False, True])
def test_right_person_after_long_contact_with_shared_hair(swap):
    """Walk up, jostle against each other for a while (same dark hair, so one
    blob), then walk apart -- either to the same sides or swapped."""
    sc = Scene()
    ox, oy = sc.offset
    tr = PersonTracker()
    merged = 0
    for i in range(70):
        t = np.clip((i - 10) / 10, 0, 1) if i < 40 else 1 - np.clip((i - 40) / 12, 0, 1)
        xa, xb = 200 + 100 * t, 440 - 100 * t + 3 * np.sin(i / 2)
        if swap and i >= 40:
            xa, xb = xb + 60 * (i - 40) / 30, xa - 60 * (i - 40) / 30
        frame, union, (a, b) = render_people(sc, sc.cam(tx=i), [(ox + xa, oy + 200), (ox + xb, oy + 196)],
                                             hair=(30, 25, 25))
        if i == 0:
            tr.select([_centroid(a)])
        sel = union * tr.update(frame, union)
        merged += person_blobs(union)[0] == 2
        _check(sel, a, b, union, i)
    assert merged > 15 and person_blobs(union)[0] == 3


def test_fragments_during_contact_and_recovery_after_losing_them():
    sc = Scene()
    ox, oy = sc.offset
    tr = PersonTracker()
    for i in range(60):
        t = np.clip((i - 5) / 8, 0, 1) if i < 30 else 1 - np.clip((i - 30) / 10, 0, 1)
        xa, xb = 200 + 100 * t, 440 - 100 * t
        frame, union, (a, b) = render_people(sc, sc.cam(), [(ox + xa, oy + 200), (ox + xb, oy + 196)])
        if 15 <= i < 30 and i % 3:  # while merged, a "hand" keeps splitting off as its own little blob
            union = union.copy()
            cv2.circle(union, (int(xa + xb) // 2, 300), 7, 1.0, -1)
        if i == 0:
            tr.select([_centroid(a)])
        if i == 48:  # simulate any wrong call: the chosen person's label is gone
            tr.labels[tr.labels > 0] = 2
        sel = union * tr.update(frame, union)
        if i != 48:
            _check(sel, a, b, union, i)


def test_detached_head_and_stray_blobs():
    sc = Scene()
    ox, oy = sc.offset
    tr = PersonTracker()
    for i in range(12):
        frame, union, (a, b) = render_people(sc, sc.cam(), [(ox + 200 + 3 * i, oy + 200), (ox + 450, oy + 200)])
        if i == 0:
            tr.select([_centroid(a)])
        if i >= 5:  # the neck vanishes from the mask: the head is a separate blob
            union = union.copy()
            union[200 - 60 - 2:200 - 60 + 2, :] = 0
        if i >= 8:  # a white speck of "person" on the wall
            cv2.circle(union, (560, 60), 9, 1.0, -1)
        sel = union * tr.update(frame, union)
        head = (a > 0.99) & (np.arange(a.shape[0])[:, None] < 200 - 60 - 4)
        assert sel[head].mean() > 0.95, i
        assert sel[_core(b)].max() < 0.05, i
        assert sel[50:70, 550:570].max() < 0.05, i


def test_refinds_chosen_person_by_colors_but_not_strangers():
    sc = Scene()
    ox, oy = sc.offset
    tr = PersonTracker()

    def frame_with(people):  # people: list of (id, x)
        return render_people(sc, sc.cam(), [(ox + x, oy + 200) for _, x in people], ids=[k for k, _ in people])

    frame, union, (a, b) = frame_with([(0, 150), (1, 450)])
    tr.select([_centroid(a)])
    tr.update(frame, union)
    for _ in range(10):  # A leaves
        frame, union, (b,) = frame_with([(1, 450)])
        assert (union * tr.update(frame, union))[_core(b)].max() < 0.1
    assert not tr.visible
    frame, union, (c, b) = frame_with([(2, 200), (1, 450)])  # a stranger walks in
    assert (union * tr.update(frame, union))[_core(c)].max() < 0.1
    frame, union, (c, b, a) = frame_with([(2, 200), (1, 450), (0, 570)])  # A comes back
    sel = union * tr.update(frame, union)
    assert sel[_core(a)].mean() > 0.9 and sel[_core(b) | _core(c)].max() < 0.1


def test_gives_up_on_points_that_hit_nobody():
    sc = Scene()
    ox, oy = sc.offset
    frame, union, _ = render_people(sc, sc.cam(), [(ox + 200, oy + 200)])
    tr = PersonTracker(pending_frames=3)
    tr.select([(600, 40)])
    for _ in range(3):
        assert tr.update(frame, union) is None  # still "everyone"
    assert tr.failed_points == [(600, 40)] and not tr.pending


# ------------------------------------------------------------------- effect
def _effect(cfg=None):
    cfg = cfg or EffectConfig(transition=0.0, trail_half_life=10.0, glow_strength=0.0)
    seg = OracleSegmenter()
    return SandevistanEffect(cfg, seg, start_active=True), seg


def _run(eff, seg, scenes, select_at=None, point=None):
    out = None
    for i, cam, (frame, union, masks) in scenes:
        if i == select_at:
            eff.select_people([point])
        seg.queue.append(union)
        out = eff.process(frame, i * DT, DT)
    return out


def test_bystander_becomes_background_and_leaves_no_trail():
    sc = Scene()
    eff, seg = _effect()
    scenes = list(_crossing(sc, n=8))
    a0 = scenes[0][2][2][0]
    out = _run(eff, seg, scenes, select_at=0, point=_centroid(a0))
    frame, union, (a, b) = scenes[-1][2]

    core_a, core_b = _core(a), _core(b)
    assert np.abs(out[core_a].astype(int) - frame[core_a].astype(int)).max() <= 1  # chosen: untouched
    ob = out[core_b].astype(float)
    assert ob[:, 1].mean() > 1.8 * ob[:, 2].mean() and ob[:, 1].mean() > 1.8 * ob[:, 0].mean()  # bystander: green

    cover = eff.trail.buf[..., 3]
    a_path = np.zeros_like(cover, bool)
    b_path = np.zeros_like(cover, bool)
    for _, _, (_, _, (am, bm)) in scenes:
        a_path |= _core(am)
        b_path |= _core(bm)
    assert cover[b_path & ~a_path].max() < 0.05  # no afterimages of the bystander
    assert cover[a_path & ~core_a].mean() > 0.3


def test_everyone_until_selected_then_back_to_everyone():
    sc = Scene()
    eff, seg = _effect()
    scenes = list(_crossing(sc, n=6))
    _run(eff, seg, scenes[:3])
    union = scenes[2][2][1]
    assert eff.mask[union > 0.99].min() > 0.99  # both people kept as people
    a3 = scenes[3][2][2][0]
    _run(eff, seg, scenes[3:], select_at=3, point=_centroid(a3))
    _, _, (a, b) = scenes[-1][2]
    assert eff.mask[_core(b)].max() < 0.1 and eff.mask[_core(a)].min() > 0.9

    eff.select_everyone()
    _run(eff, seg, scenes[-1:])
    assert eff.mask[_core(b)].min() > 0.9


# ------------------------------------------------------------ video + picker
class _ByTime:
    """Oracle segmenter answering with the mask of the frame at ``ts``."""

    def __init__(self, per_frame):
        self.per_frame = per_frame

    def __call__(self, frame, ts):
        return self.per_frame[min(len(self.per_frame) - 1, int(round(ts * FPS / 1000)))]


def _two_person_clip(path, n=45):
    sc = Scene(320, 192)
    ox, oy = sc.offset
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (sc.w, sc.h))
    unions, truth = [], []
    for i in range(n):
        f, u, (a, b) = render_people(sc, sc.cam(tx=1.5 * i), [(ox + 60 + 4 * i, oy + 110), (ox + 250 - 3 * i, oy + 112)],
                                     radius=(14, 40))
        vw.write(f)
        unions.append(u)
        truth.append((a, b))
    vw.release()
    return unions, truth


def test_picker_selects_person_and_reports_reproducible_point(tmp_path):
    from sandevistan.picker import PeoplePicker

    src = tmp_path / "in.mp4"
    unions, truth = _two_person_clip(src)
    p = PeoplePicker(src, _ByTime(unions), start_time=0.5)
    try:
        assert p.index == 15 and len(p.cutouts) == 2
        assert p.selection().points == []  # nobody chosen = nobody gets the effect
        a, _ = truth[15]
        p.click(*_centroid(a))
        sel = p.selection()
        assert sel is not None and abs(sel.time - 0.5) < 1e-6 and len(sel.points) == 1
        x, y = sel.pixels(320, 192)[0]
        assert a[int(y), int(x)] > 0.5  # the reported point is on the chosen person
        assert p.render().shape == (192, 320, 3)
        p.click(*_centroid(a))  # clicking again unchooses
        assert p.selection().points == []
        p.load(30)
        assert p.index == 30 and not p.selected
    finally:
        p.close()


def test_video_with_selection_greens_the_bystander(tmp_path):
    from sandevistan.timeline import Schedule
    from sandevistan.video import process_video

    src, dst = tmp_path / "in.mp4", tmp_path / "out.mp4"
    unions, truth = _two_person_clip(src)
    cx, cy = _centroid(truth[10][0])
    seg = OracleSegmenter()
    seg.queue = list(unions)
    sel = Selection([(cx / 320, cy / 192)], time=10 / FPS)
    n = process_video(src, dst, Schedule.from_ranges("0.3-end"), EffectConfig(transition=0.1), seg,
                      quiet=True, selection=sel)
    assert n == len(unions)

    out_cap, src_cap = cv2.VideoCapture(str(dst)), cv2.VideoCapture(str(src))
    outs = [out_cap.read()[1] for _ in range(n)]
    srcs = [src_cap.read()[1] for _ in range(n)]
    for i in (15, 40):  # before and after they cross (while crossing, both get it)
        a, b = truth[i]
        ca, cb = _core(a, 2), _core(b, 2)
        da = np.abs(outs[i][ca].astype(float) - srcs[i][ca].astype(float)).mean()
        db = np.abs(outs[i][cb].astype(float) - srcs[i][cb].astype(float)).mean()
        assert da < 8, (i, da)  # chosen person: untouched (up to compression)
        assert db > 30, (i, db)  # bystander: graded like the background


def test_video_with_selection_mid_clip_is_all_background_before_it(tmp_path):
    from sandevistan.timeline import Schedule
    from sandevistan.video import process_video

    src, dst = tmp_path / "in.mp4", tmp_path / "out.mp4"
    unions, truth = _two_person_clip(src)
    cx, cy = _centroid(truth[35][0])  # picked late: at frame 35
    seg = OracleSegmenter()
    seg.queue = list(unions)
    process_video(src, dst, Schedule.from_ranges("0-end"), EffectConfig(transition=0.1), seg, quiet=True,
                  selection=Selection([(cx / 320, cy / 192)], time=35 / FPS))
    out_cap, src_cap = cv2.VideoCapture(str(dst)), cv2.VideoCapture(str(src))
    outs = [out_cap.read()[1] for _ in range(len(unions))]
    srcs = [src_cap.read()[1] for _ in range(len(unions))]
    diff = lambda i, m: np.abs(outs[i][_core(m, 2)].astype(float) - srcs[i][_core(m, 2)].astype(float)).mean()  # noqa: E731
    for i in (10, 20):  # before the pick: both people are background
        assert diff(i, truth[i][0]) > 30 and diff(i, truth[i][1]) > 30, i
    a, b = truth[42]  # after: only the chosen one keeps their real look
    assert diff(42, a) < 8 and diff(42, b) > 30


def test_video_with_nobody_chosen_greens_everyone(tmp_path):
    from sandevistan.timeline import Schedule
    from sandevistan.video import process_video

    src, dst = tmp_path / "in.mp4", tmp_path / "out.mp4"
    unions, truth = _two_person_clip(src)
    seg = OracleSegmenter()
    seg.queue = list(unions)
    process_video(src, dst, Schedule.from_ranges("0-end"), EffectConfig(transition=0.1), seg, quiet=True,
                  selection=Selection([], time=1.0))  # the time doesn't matter: nobody, from the start
    out_cap, src_cap = cv2.VideoCapture(str(dst)), cv2.VideoCapture(str(src))
    outs = [out_cap.read()[1] for _ in range(len(unions))]
    srcs = [src_cap.read()[1] for _ in range(len(unions))]
    for i in (10, 40):
        for m in truth[i]:
            c = _core(m, 2)
            assert np.abs(outs[i][c].astype(float) - srcs[i][c].astype(float)).mean() > 30, i


def test_cli_parses_targets():
    from sandevistan.cli import build_parser

    a = build_parser().parse_args(["video", "x.mp4", "--always", "--target", "0.4,0.6", "--target", "0.7,0.5",
                                   "--select-at", "1.5"])
    assert a.target == [(0.4, 0.6), (0.7, 0.5)] and a.select_at == "1.5" and not a.pick
    with pytest.raises(SystemExit):
        build_parser().parse_args(["video", "x.mp4", "--always", "--target", "400,300"])
    with pytest.raises(SystemExit):
        build_parser().parse_args(["video", "x.mp4", "--always", "--pick", "--target", "0.4,0.6"])
    assert build_parser().parse_args(["video", "x.mp4", "--always", "--nobody"]).nobody
    assert Selection([], 0.0).as_args() == "--nobody"


def test_bystander_is_painted_over_afterimages_left_while_merged():
    """A walks right through B (who stands still): while merged their blob,
    B included, leaves afterimages. Once apart, B must show the green
    background, not those afterimages."""
    sc = Scene()
    eff, seg = _effect()
    ox, oy = sc.offset
    scenes = [(i, None, render_people(sc, sc.cam(), [(ox + 150 + 15 * i, oy + 200), (ox + 330, oy + 205)]))
              for i in range(26)]
    a0 = scenes[0][2][2][0]
    out = _run(eff, seg, scenes, select_at=0, point=_centroid(a0))
    frame, union, (a, b) = scenes[-1][2]
    core_b = _core(b)
    assert eff.trail.buf[..., 3][core_b].mean() > 0.3  # afterimages really are under B
    graded = cv2.convertScaleAbs(eff.grade_green(frame.astype(np.float32) / 255.0), alpha=255.0)
    assert np.abs(out[core_b].astype(int) - graded[core_b].astype(int)).max() <= 2
