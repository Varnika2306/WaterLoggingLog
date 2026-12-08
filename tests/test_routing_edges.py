"""Routing checks on a tiny synthetic graph (no OSM download). Run: python -m pytest tests/test_routing_edges.py"""
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.routing import Router  # noqa: E402


def make_router():
    """Two nodes joined by two parallel segments: key 0 is faster but flooded (blocked), key 1 is slower."""
    g = nx.MultiDiGraph()
    g.add_node(1, x=77.50, y=12.90)
    g.add_node(2, x=77.51, y=12.90)
    g.add_edge(1, 2, 0, highway="primary", length=1000.0, travel_time=60.0)
    g.add_edge(1, 2, 1, highway="secondary", length=1500.0, travel_time=150.0)
    r = object.__new__(Router)
    r.g = g
    r.node_ids = np.array([1, 2])
    r.node_lonlat = np.array([[77.50, 12.90], [77.51, 12.90]])
    return r


def test_blocked_parallel_segment_is_not_reported():
    r = make_router()
    blocked = frozenset({(1, 2, 0)})
    path = r._path(1, 2, blocked)
    assert path == [1, 2]
    assert r._edges(path, blocked) == [(1, 2, 1)]
    d = r._describe(path, None, None, (blocked, frozenset(), frozenset()))
    assert d["km"] == 1.5                      # the open segment, not the blocked 1.0 km one
    assert d["min_free"] == 2.5                # 150 s
    assert d["edges"] == [(1, 2, 1)]


def test_unblocked_picks_cheapest_and_matches_km_and_minutes():
    r = make_router()
    d = r._describe([1, 2], None)
    assert d["km"] == 1.0 and abs(d["min_free"] - 1.0) < 1e-9
    assert d["min"] >= d["min_free"] and d["min_low"] <= d["min"] <= d["min_high"]


def test_all_parallel_segments_blocked_falls_back_instead_of_crashing():
    r = make_router()
    blocked = frozenset({(1, 2, 0), (1, 2, 1)})
    assert r._edges([1, 2], blocked) == [(1, 2, 0)]   # cheapest, used only when soft rules apply
    assert r._path(1, 2, blocked) is None


def test_slow_zone_changes_the_choice_consistently():
    r = make_router()
    slow = frozenset({(1, 2, 0)})            # amber: 60 s x 3 = 180 s vs 150 s + distance cost
    path = r._path(1, 2, frozenset(), slow)
    assert r._edges(path, frozenset(), slow) == [(1, 2, 1)]


def test_same_node_route_is_zero_length():
    r = make_router()
    d = r._describe([1], None)
    assert d["km"] == 0 and d["min"] == 0 and d["edges"] == []


def test_snap_distance():
    r = make_router()
    assert r.snap_distance_m(12.90, 77.50) < 1
    assert 90 < r.snap_distance_m(12.901, 77.50) < 130      # about 111 m north of node 1
    assert r.snap_distance_m(19.07, 72.87) > 100_000        # Mumbai
