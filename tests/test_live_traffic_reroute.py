"""Crowdsourced live GPS traffic and step-by-step rerouting, on a synthetic graph (no OSM download).

The graph is a Y: A -> B -> C -> D is the usual route, and B -> E -> D is a longer detour.
A jam reported by five probes on C -> D must make the detour the fastest route, and must make
the mid-journey rerouter offer a Switch recommendation.

Run: python -m pytest tests/test_live_traffic_reroute.py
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

USUAL = [(1, 2, 0), (2, 3, 0), (3, 4, 0)]
DETOUR = [(2, 5, 0), (5, 4, 0)]
JAMMED = (3, 4, 0)

# No hotspots assessed: this file tests traffic, not flood zones.
NO_ZONES = pd.DataFrame(columns=["id", "name", "status", "lat", "lon"])


def make_graph():
    """A(1) -> B(2) -> C(3) -> D(4) at 1 km / 60 s per segment, plus B -> E(5) -> D at 1 km / 70 s."""
    g = nx.MultiDiGraph()
    for n, (x, y) in {
        1: (77.500, 12.900),
        2: (77.510, 12.900),
        3: (77.520, 12.900),
        4: (77.530, 12.900),
        5: (77.520, 12.915),
    }.items():
        g.add_node(n, x=x, y=y)
    for (u, v, k), seconds in {
        (1, 2, 0): 60.0,
        (2, 3, 0): 60.0,
        (3, 4, 0): 60.0,
        (2, 5, 0): 70.0,
        (5, 4, 0): 70.0,
    }.items():
        g.add_edge(u, v, k, highway="primary", length=1000.0, travel_time=seconds)
    return g


def make_router(g):
    r = object.__new__(Router)
    r.g = g
    r.node_ids = np.array(list(g.nodes))
    r.node_lonlat = np.array([[g.nodes[n]["x"], g.nodes[n]["y"]] for n in g.nodes])
    return r


def jam_edge(engine, edge, n_vehicles=5, speed_mps=2.0, ts=None):
    """Feed `n_vehicles` distinct probes crawling along `edge`, as the phone app would."""
    g = engine.g
    u, v, _ = edge
    lat = (g.nodes[u]["y"] + g.nodes[v]["y"]) / 2.0
    lon = (g.nodes[u]["x"] + g.nodes[v]["x"]) / 2.0
    at = time.time() if ts is None else ts
    for i in range(n_vehicles):
        engine.ingest_ping(
            session_id=f"probe-{edge}-{i}",
            lat=lat,
            lon=lon,
            speed_mps=speed_mps,
            heading_deg=90.0,
            accuracy_m=5.0,
            ts=at,
        )


def test_free_flow_picks_the_usual_route():
    r = make_router(make_graph())
    res = r.route((12.900, 77.500), (12.900, 77.530), NO_ZONES)
    assert res["usual"] is not None
    assert res["usual"]["edges"] == USUAL


def test_probe_snaps_to_the_road_it_is_driving_on():
    g = make_graph()
    engine = LiveTrafficEngine(g)
    edge, dist_m = engine.match_gps(12.900, 77.515, heading_deg=90.0, speed_mps=8.0, accuracy_m=5.0)
    assert edge == (2, 3, 0), edge
    assert dist_m < 60.0


def test_five_probes_on_a_jammed_segment_report_live_seconds():
    g = make_graph()
    engine = LiveTrafficEngine(g)
    jam_edge(engine, JAMMED)
    live = engine.live_edge_times(hour=10)
    assert JAMMED in live
    # 1 km at 2 m/s is 500 s; the fused value must be close to the probes, not the 60 s prior.
    assert 350.0 < live[JAMMED] < 650.0, live[JAMMED]


def test_one_parked_car_does_not_take_over_the_prior():
    g = make_graph()
    engine = LiveTrafficEngine(g)
    jam_edge(engine, JAMMED, n_vehicles=1)
    live = engine.live_edge_times(hour=10)
    assert live[JAMMED] < 350.0, "one vehicle must only partly move the fused time"


def test_live_jam_makes_the_router_take_the_detour():
    g = make_graph()
    engine = LiveTrafficEngine(g)
    jam_edge(engine, JAMMED)
    live = engine.live_edge_times(hour=10)
    r = make_router(g)

    without_live = r.route((12.900, 77.500), (12.900, 77.530), NO_ZONES)
    assert without_live["usual"]["edges"] == USUAL

    with_live = r.route((12.900, 77.500), (12.900, 77.530), NO_ZONES, hour=10, live_times=live)
    # A -> B is shared; from B the live jam on C -> D makes the E detour the fastest way in.
    assert with_live["usual"]["edges"] == [(1, 2, 0)] + DETOUR, with_live["usual"]["edges"]
    assert with_live["usual"]["min"] > 0


def test_navigation_step_offers_a_switch_around_the_jam():
    g = make_graph()
    engine = LiveTrafficEngine(g)
    jam_edge(engine, JAMMED)
    live = engine.live_edge_times(hour=10)
    r = make_router(g)

    step = r.navigation_step(
        pos=(12.900, 77.500),
        dest=(12.900, 77.530),
        active_edges=USUAL,
        assessed=NO_ZONES,
        hour=10,
        live_times=live,
        last_reroute_ts=0.0,
        now_ts=time.time(),
    )
    assert step["on_route"] is True
    assert step["jam_ahead_min"] >= 2.0
    assert step["active_live_segments"], "the jammed segment must be flagged for the map overlay"
    assert step["recommended_switch"] is not None
    # The drive's speed profile covers the whole active route, in order.
    assert [tuple(e["edge"]) for e in step["speed_profile"]] == USUAL
    switch = step["recommended_switch"]
    assert switch["delta_min"] < 0
    # The switch keeps the road you are already on, then branches at B.
    assert [tuple(e) for e in switch["edges"]] == [(1, 2, 0)] + DETOUR


def test_navigation_step_keeps_the_route_when_nothing_is_wrong():
    g = make_graph()
    engine = LiveTrafficEngine(g)
    r = make_router(g)
    step = r.navigation_step(
        pos=(12.900, 77.500),
        dest=(12.900, 77.530),
        active_edges=USUAL,
        assessed=NO_ZONES,
        hour=10,
        live_times=engine.live_edge_times(hour=10),
        last_reroute_ts=0.0,
        now_ts=time.time(),
    )
    assert step["status"] == "on_route"
    assert step["recommended_switch"] is None


def test_navigation_step_reroutes_when_off_the_active_route():
    g = make_graph()
    engine = LiveTrafficEngine(g)
    r = make_router(g)
    step = r.navigation_step(
        pos=(12.915, 77.520),  # on the detour, not on the active route
        dest=(12.900, 77.530),
        active_edges=USUAL,
        assessed=NO_ZONES,
        hour=10,
        live_times=engine.live_edge_times(hour=10),
        last_reroute_ts=0.0,
        now_ts=time.time(),
    )
    assert step["status"] == "rerouted_off_route"
    assert step["on_route"] is False
