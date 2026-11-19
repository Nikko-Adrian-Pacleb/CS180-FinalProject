import math

import pytest

from sandevistan.timeline import Schedule, SmoothToggle, parse_timestamp


@pytest.mark.parametrize(
    "text,expected",
    [("12", 12.0), ("12.5", 12.5), (".5", 0.5), ("1:02.5", 62.5), ("1:02:03.25", 3723.25), (" 0:07 ", 7.0)],
)
def test_parse_timestamp(text, expected):
    assert parse_timestamp(text) == pytest.approx(expected)


@pytest.mark.parametrize("bad", ["", "abc", "1:2:3:4", "-3"])
def test_parse_timestamp_rejects(bad):
    with pytest.raises(ValueError):
        parse_timestamp(bad)


def test_ranges():
    s = Schedule.from_ranges("6-8.5, 1.5-0:04, 12-end")
    assert s.ranges == [(1.5, 4.0), (6.0, 8.5), (12.0, math.inf)]
    assert not s.active_at(1.49) and s.active_at(1.5) and s.active_at(3.99) and not s.active_at(4.0)
    assert s.active_at(7) and s.active_at(1e6)
    with pytest.raises(ValueError):
        Schedule.from_ranges("5-3")


def test_toggles():
    s = Schedule.from_toggles("4, 1.5, 6")
    assert s.ranges == [(1.5, 4.0), (6.0, math.inf)]
    assert Schedule.from_toggles("2", start_active=True).ranges == [(0.0, 2.0)]


def test_smooth_toggle_fades_monotonically():
    t = SmoothToggle(duration=0.5)
    assert t.eased == 0 and t.idle
    t.toggle()
    vals = [t.update(0.05) for _ in range(12)]
    assert all(b >= a for a, b in zip(vals, vals[1:]))
    assert 0 < vals[0] < 0.05  # eased start, not a jump
    assert vals[9] == pytest.approx(1.0) and vals[8] < 1.0  # takes the full 0.5 s
    t.toggle()
    down = [t.update(0.05) for _ in range(12)]
    assert all(b <= a for a, b in zip(down, down[1:]))
    assert t.idle


def test_toggle_reverses_mid_fade_without_jumping():
    t = SmoothToggle(duration=1.0)
    t.toggle()
    for _ in range(3):
        t.update(0.1)
    before = t.eased
    t.toggle()
    after = t.update(0.01)
    assert abs(after - before) < 0.02
