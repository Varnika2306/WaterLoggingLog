"""Run: python -m pytest tests/test_travel_time.py  (or python tests/test_travel_time.py)"""
import os
import sys

import networkx as nx
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import travel_time as tt


def synthetic():
    """A tiny graph: 9.3 km of primary road that takes 14 min at free flow, plus one empty edge."""
    g = nx.MultiDiGraph()
    g.add_edge(1, 2, 0, highway="primary", length=9300, travel_time=14 * 60)
    g.add_edge(2, 3, 0, highway=["secondary", "tertiary"], length=1000, travel_time=0)
    g.add_edge(3, 4, 0, highway="primary_link", length=500, travel_time=60)
    return g


def test_period_boundaries():
    assert [tt.period(h) for h in (0, 5, 6, 7, 8, 10, 11, 16, 17, 20, 21, 22, 23)] == [0, 0, 1, 1, 2, 2, 1, 1, 2, 2, 1, 0, 0]
    assert tt.period(24) == 0 and tt.period(-1) == 0 and tt.period(8.9) == 2


def test_peak_is_slower_than_free_flow():
    g = synthetic()
    free, typ, low, high = tt.typical_minutes(g, [(1, 2, 0)], hour=9)
    assert free == 14.0
    assert typ > free * 1.5          # 14 min free-flow must not stay 14 min at peak
    assert low < typ < high


def test_night_close_to_free_flow_and_ordering():
    g = synthetic()
    e = [(1, 2, 0)]
    night = tt.typical_minutes(g, e, 2)[1]
    mid = tt.typical_minutes(g, e, 13)[1]
    peak = tt.typical_minutes(g, e, 18)[1]
    assert 14 <= night < mid < peak


def test_odd_inputs_do_not_crash():
    g = synthetic()
    assert tt.typical_minutes(g, [], 9) == (0.0, 0.0, 0.0, 0.0)       # empty route
    assert tt.typical_minutes(g, [(2, 3, 0)], 9)[1] > 0.0              # zero-time edge: time comes from its length, list highway
    assert tt.slowdown(None, 9) == pytest.approx(tt.DEFAULT_SLOWDOWN[1])             # missing tag
    assert tt.slowdown("primary_link", 9) == tt.slowdown("primary", 9)  # link uses parent type
    assert tt.slowdown("living_street", 9) == pytest.approx(tt.DEFAULT_SLOWDOWN[1])  # unknown type


def test_range_brackets_typical():
    g = synthetic()
    free, typ, low, high = tt.typical_minutes(g, [(1, 2, 0), (3, 4, 0)], 9)
    assert abs(low - typ * tt.RANGE_LOW) < 1e-9 and abs(high - typ * tt.RANGE_HIGH) < 1e-9


def test_rain_slowdown_is_monotonic_and_capped():
    g = synthetic()
    edge = [(1, 2, 0)]
    dry = tt.typical_minutes(g, edge, 9)[1]
    light_rain = tt.typical_minutes(g, edge, 9, rain_mm_h=10)[1]
    heavy_rain = tt.typical_minutes(g, edge, 9, rain_mm_h=50)[1]
    extreme_rain = tt.typical_minutes(g, edge, 9, rain_mm_h=300)[1]

    assert dry < light_rain < heavy_rain
    assert extreme_rain == heavy_rain


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
