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


def make_route_router(coords, edges, red=(), amber=()):
    g = nx.MultiDiGraph()
    for node, (lon, lat) in coords.items():
        g.add_node(node, x=lon, y=lat)
    for u, v, key, length, seconds in edges:
        g.add_edge(u, v, key, highway="primary", length=length, travel_time=seconds)
    r = object.__new__(Router)
    r.g = g
    r.node_ids = np.array(list(coords))
    r.node_lonlat = np.array([coords[node] for node in coords])
    r.zones = lambda _assessed: None
    r._affected = lambda _zones: (set(red), set(amber))
    return r


def test_safe_alternatives_avoid_amber_segments():
    """An amber segment in the middle of the trip is closed for every offered route."""
    coords = {
        0: (77.49, 12.90),
        1: (77.50, 12.90),
        2: (77.51, 12.90),
        3: (77.51, 12.91),
        4: (77.52, 12.90),
        6: (77.53, 12.90),
    }
    edges = [
        (0, 1, 0, 1000.0, 60.0),
        (1, 2, 0, 1000.0, 60.0),
        (2, 4, 0, 1000.0, 60.0),
        (1, 3, 0, 1500.0, 100.0),
        (3, 4, 0, 1500.0, 100.0),
        (4, 6, 0, 1000.0, 60.0),
    ]
    r = make_route_router(coords, edges, amber={(2, 4, 0)})

    result = r.route((12.90, 77.49), (12.90, 77.53), assessed=None)

    assert result["options"]
    assert all((2, 4, 0) not in option["edges"] for option in result["options"])


def test_the_street_a_trip_ends_on_is_slowed_not_closed():
    """A destination next to a flagged spot must still get a safe route: its own street is unavoidable."""
    coords = {1: (77.50, 12.90), 2: (77.51, 12.90), 4: (77.52, 12.90)}
    edges = [(1, 2, 0, 1000.0, 60.0), (2, 4, 0, 1000.0, 60.0)]
    r = make_route_router(coords, edges, amber={(2, 4, 0)})

    result = r.route((12.90, 77.50), (12.90, 77.52), assessed=None)

    assert result["options"], "the only way in is the flagged end street: offer it, not 'no safe route'"
    assert (2, 4, 0) in result["slow_edges"], "it stays flagged as risky"


def test_route_count_setting_limits_safe_alternatives():
    coords = {
        1: (77.50, 12.90),
        2: (77.51, 12.90),
        3: (77.51, 12.91),
        4: (77.52, 12.90),
    }
    edges = [
        (1, 2, 0, 1000.0, 60.0),
        (2, 4, 0, 1000.0, 60.0),
        (1, 3, 0, 1500.0, 100.0),
        (3, 4, 0, 1500.0, 100.0),
    ]
    r = make_route_router(coords, edges)
    result = r.route((12.90, 77.50), (12.90, 77.52), assessed=None, max_options=1)
    assert result["options"]
    assert len(result["options"]) == 1


def test_time_of_day_changes_route_ranking():
    g = nx.MultiDiGraph()
    for node in range(1, 5):
        g.add_node(node, x=77.50 + node * 0.001, y=12.90)
    g.add_edge(1, 2, 0, highway="primary", length=500.0, travel_time=45.0)
    g.add_edge(2, 4, 0, highway="primary", length=500.0, travel_time=45.0)
    g.add_edge(1, 3, 0, highway="motorway", length=500.0, travel_time=55.0)
    g.add_edge(3, 4, 0, highway="motorway", length=500.0, travel_time=55.0)
    r = object.__new__(Router)
    r.g = g

    assert r._path(1, 4, hour=0) == [1, 2, 4]
    assert r._path(1, 4, hour=18) == [1, 3, 4]


def test_offers_safe_extended_detour_when_practical_cap_excludes_it():
    coords = {
        1: (77.50, 12.90),
        2: (77.51, 12.90),
        3: (77.52, 12.90),
        4: (77.53, 12.90),
        5: (77.50, 12.91),
    }
    edges = [
        (1, 2, 0, 1000.0, 60.0),
        (2, 3, 0, 1000.0, 60.0),
        (3, 4, 0, 1000.0, 60.0),
        (1, 5, 0, 4000.0, 600.0),
        (5, 4, 0, 4000.0, 600.0),
    ]
    r = make_route_router(coords, edges, red={(2, 3, 0)})

    result = r.route((12.90, 77.50), (12.90, 77.53), assessed=None)

    assert result["usual"] is not None
    assert result["safe"] is not None
    assert result["safe"]["extended_detour"] is True
    assert result["unsafe_options"] == []
    assert all((2, 3, 0) not in option["edges"] for option in result["options"])
    assert all(not option["crosses"] for option in result["options"])


def test_returns_marked_unsafe_routes_when_every_path_crosses_a_risk_zone():
    """Every middle segment is red (start and end streets are clear): only unsafe routes remain."""
    coords = {
        0: (77.49, 12.90),
        1: (77.50, 12.90),
        2: (77.51, 12.90),
        3: (77.52, 12.90),
        4: (77.53, 12.90),
        5: (77.50, 12.91),
        6: (77.54, 12.90),
    }
    edges = [
        (0, 1, 0, 1000.0, 60.0),
        (1, 2, 0, 1000.0, 60.0),
        (2, 3, 0, 1000.0, 60.0),
        (3, 4, 0, 1000.0, 60.0),
        (1, 5, 0, 4000.0, 600.0),
        (5, 4, 0, 4000.0, 600.0),
        (4, 6, 0, 1000.0, 60.0),
    ]
    blocked = {(1, 2, 0), (2, 3, 0), (3, 4, 0), (1, 5, 0), (5, 4, 0)}
    r = make_route_router(coords, edges, red=blocked)

    result = r.route((12.90, 77.49), (12.90, 77.54), assessed=None)

    assert result["usual"] is not None
    assert result["safe"] is None
    assert result["options"] == []
    assert result["unsafe_options"]
    assert all(option["unsafe"] for option in result["unsafe_options"])
    assert all(any(edge in blocked for edge in option["edges"]) for option in result["unsafe_options"])
