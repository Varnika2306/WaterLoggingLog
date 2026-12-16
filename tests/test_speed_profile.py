"""Speed model for the simulated drive: it must follow the road, not one constant.

Run: python -m pytest tests/test_speed_profile.py
"""
import os
import sys
import time

import networkx as nx
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.live_traffic import LiveTrafficEngine  # noqa: E402
from pipeline.routing import Router  # noqa: E402

MOTORWAY = (1, 2, 0)
TERTIARY = (2, 3, 0)
NO_ZONES = pd.DataFrame(columns=["id", "name", "status", "lat", "lon"])


def make_graph():
    """One kilometre of motorway, then one kilometre of tertiary road."""
    g = nx.MultiDiGraph()
    for n, (x, y) in {1: (77.500, 12.900), 2: (77.510, 12.900), 3: (77.520, 12.900)}.items():
        g.add_node(n, x=x, y=y)
    g.add_edge(*MOTORWAY, highway="motorway", length=1000.0, travel_time=55.0)
    g.add_edge(*TERTIARY, highway="tertiary", length=1000.0, travel_time=120.0)
    return g


def make_router(g):
    r = object.__new__(Router)
    r.g = g
    r.node_ids = np.array(list(g.nodes))
    r.node_lonlat = np.array([[g.nodes[n]["x"], g.nodes[n]["y"]] for n in g.nodes])
    return r


def mps_by_edge(profile):
    return {tuple(p["edge"]): p["mps"] for p in profile}


def test_highway_is_much_faster_than_a_minor_road():
    r = make_router(make_graph())
    speeds = mps_by_edge(r.route_profile([MOTORWAY, TERTIARY], hour=23))
    assert speeds[MOTORWAY] > 2 * speeds[TERTIARY], speeds
    # 1 km of motorway late at night is roughly 50-60 km/h; a tertiary road about 20-25 km/h.
    assert 13.0 < speeds[MOTORWAY] < 17.5, speeds[MOTORWAY] * 3.6
    assert 5.5 < speeds[TERTIARY] < 7.5, speeds[TERTIARY] * 3.6


def test_rush_hour_is_slower_than_late_night():
    r = make_router(make_graph())
    night = mps_by_edge(r.route_profile([MOTORWAY, TERTIARY], hour=23))
    peak = mps_by_edge(r.route_profile([MOTORWAY, TERTIARY], hour=9))
    assert peak[MOTORWAY] < night[MOTORWAY]
    assert peak[TERTIARY] < night[TERTIARY]


def test_rain_and_flood_slow_the_profile():
    r = make_router(make_graph())
    dry = mps_by_edge(r.route_profile([MOTORWAY, TERTIARY], hour=9))
    wet = mps_by_edge(r.route_profile([MOTORWAY, TERTIARY], hour=9, rain_mm_h=50.0))
    assert wet[MOTORWAY] < dry[MOTORWAY]

    flooded = mps_by_edge(r.route_profile([MOTORWAY, TERTIARY], hour=9, heavy={TERTIARY}))
    assert flooded[TERTIARY] < dry[TERTIARY]


def test_live_traffic_sets_the_speed_on_that_segment():
    g = make_graph()
    engine = LiveTrafficEngine(g)
    for i in range(5):
        engine.ingest_ping(
            session_id=f"probe-{i}", lat=12.900, lon=77.505,
            speed_mps=2.0, heading_deg=90.0, accuracy_m=5.0, ts=time.time(),
        )
    live = engine.live_edge_times(hour=23)
    r = make_router(g)
    free = mps_by_edge(r.route_profile([MOTORWAY], hour=23))
    jammed = mps_by_edge(r.route_profile([MOTORWAY], hour=23, live_times=live))
    assert MOTORWAY in live
    assert jammed[MOTORWAY] < 0.5 * free[MOTORWAY], (jammed, free)
    assert 1.5 < jammed[MOTORWAY] < 2.5, jammed[MOTORWAY]  # ~2 m/s, what the probes reported


def test_profile_is_ordered_and_cumulative():
    r = make_router(make_graph())
    profile = r.route_profile([MOTORWAY, TERTIARY], hour=23)
    assert [tuple(p["edge"]) for p in profile] == [MOTORWAY, TERTIARY]
    assert profile[0]["km_at_end"] == 1.0
    assert profile[1]["km_at_end"] == 2.0
    for p in profile:
        assert p["seconds"] > 0 and p["mps"] > 0
        assert abs(p["mps"] - p["length_m"] / p["seconds"]) < 0.05


def test_unknown_edges_are_skipped():
    r = make_router(make_graph())
    profile = r.route_profile([MOTORWAY, (7, 8, 0)], hour=23)
    assert [tuple(p["edge"]) for p in profile] == [MOTORWAY]


def test_navigation_step_carries_the_profile_for_the_whole_route():
    g = make_graph()
    engine = LiveTrafficEngine(g)
    r = make_router(g)
    step = r.navigation_step(
        pos=(12.900, 77.500),
        dest=(12.900, 77.520),
        active_edges=[MOTORWAY, TERTIARY],
        assessed=NO_ZONES,
        hour=23,
        live_times=engine.live_edge_times(hour=23),
        last_reroute_ts=0.0,
        now_ts=time.time(),
    )
    profile = step.get("speed_profile")
    assert profile is not None
    assert [tuple(p["edge"]) for p in profile] == [MOTORWAY, TERTIARY]
