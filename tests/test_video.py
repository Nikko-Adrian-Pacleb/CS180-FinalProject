import cv2
import numpy as np

from sandevistan.config import EffectConfig
from sandevistan.timeline import Schedule
from sandevistan.video import process_video
from synthetic import OracleSegmenter, Scene

FPS = 30


def _make_clip(path, n=60):
    sc = Scene(320, 192)
    ox, oy = sc.offset
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (sc.w, sc.h))
    masks = []
    for i in range(n):
        f, m = sc.render(sc.cam(tx=2 * i), (ox + 60 + 5 * i, oy + 110), radius=(14, 40))
        vw.write(f)
        masks.append(m)
    vw.release()
    return masks


def _read(path):
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    return frames


def test_video_schedule_switches_effect(tmp_path):
    src, dst = tmp_path / "in.mp4", tmp_path / "out.mp4"
    masks = _make_clip(src)
    seg = OracleSegmenter()
    seg.queue = list(masks)
    n = process_video(src, dst, Schedule.from_ranges("0.5-1.2"), EffectConfig(transition=0.1), seg, quiet=True)
    assert n == len(masks)

    inp, out = _read(src), _read(dst)
    assert len(out) == len(inp)

    def greenness(f, m):
        bg = f[m < 0.01].astype(float)
        return bg[:, 1].mean() - 0.5 * (bg[:, 0].mean() + bg[:, 2].mean())

    for i in (5, 12):  # before the range: unchanged (up to compression)
        assert np.abs(out[i].astype(float) - inp[i].astype(float)).mean() < 4
    for i in (24, 30):  # inside the range (after the 0.1 s fade): green
        assert greenness(out[i], masks[i]) > greenness(inp[i], masks[i]) + 40
    for i in (45, 55):  # after the range and fade-out: back to normal
        assert np.abs(out[i].astype(float) - inp[i].astype(float)).mean() < 4


def test_video_warns_when_a_range_overheats(tmp_path, capsys):
    src, dst = tmp_path / "in.mp4", tmp_path / "out.mp4"
    masks = _make_clip(src)
    seg = OracleSegmenter()
    seg.queue = list(masks)
    cfg = EffectConfig(transition=0.1, time_scale=0.0, max_lag=0.5)  # frozen world: overheats after ~0.55 s
    process_video(src, dst, Schedule.from_ranges("0.2-end"), cfg, seg, quiet=True)
    err = capsys.readouterr().err
    assert "overheat" in err.lower() and "--max-lag" in err
    assert "--time-scale 1" in err  # how to get the original, unlimited effect (e.g. with --always)
