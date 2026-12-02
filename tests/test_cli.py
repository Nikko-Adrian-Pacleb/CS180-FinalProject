import pytest

from sandevistan.cli import _config, build_parser
from sandevistan.config import EffectConfig
from sandevistan.effect import SandevistanEffect
from sandevistan.live import hud_text, next_time_scale
from synthetic import OracleSegmenter, Scene


def test_time_flags_reach_the_effect_config():
    args = build_parser().parse_args(
        ["video", "in.mp4", "--always", "--time-scale", "0.1", "--max-lag", "2.5", "--time-interp", "blend"])
    cfg = _config(args)
    assert (cfg.time_scale, cfg.max_lag, cfg.time_interp) == (0.1, 2.5, "blend")


def test_time_bending_is_on_by_default():
    cfg = _config(build_parser().parse_args(["live"]))
    assert (cfg.time_scale, cfg.max_lag, cfg.time_interp) == (0.25, 4.0, "flow")


@pytest.mark.parametrize("flag,value", [("--time-scale", "1.5"), ("--time-scale", "-0.1"), ("--max-lag", "0")])
def test_time_flags_reject_out_of_range_values(flag, value):
    with pytest.raises(SystemExit):
        build_parser().parse_args(["live", flag, value])


def test_t_key_cycles_world_speeds():
    seq = [0.25]
    for _ in range(4):
        seq.append(next_time_scale(seq[-1]))
    assert seq == [0.25, 0.1, 0.0, 1.0, 0.25]
    assert next_time_scale(0.3) == 0.1  # a custom --time-scale continues from the closest preset


def test_hud_reports_world_speed_lag_and_overheat():
    sc = Scene()
    ox, oy = sc.offset
    f, m = sc.render(sc.cam(), (ox + 300, oy + 190))
    seg = OracleSegmenter()
    seg.next_mask = m
    eff = SandevistanEffect(EffectConfig(transition=0.0), seg, start_active=True)
    for i in range(12):
        eff.process(f, i / 30, 1 / 30)
    label, info, world = hud_text(eff, 30.0)
    assert "ENGAGED" in label and "fps" in info
    assert "world 0.25x" in world and "lag 0.3s" in world
    eff.overheated = True
    label, _, _ = hud_text(eff, 30.0)
    assert "OVERHEAT" in label
