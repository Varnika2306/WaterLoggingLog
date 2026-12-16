"""Live GPS traffic engine and the in-trip rerouter, on small synthetic road graphs (no OSM download).

Run: python -m pytest tests/test_live_traffic.py
"""
import os
import sys
import time

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pipeline import live_traffic  # noqa: E402
from pipeline.live_traffic import LiveTrafficEngine  # noqa: E402
from pipeline.routing import Router  # noqa: E402

LAT = 12.95
A, B, C = 1, 2, 3  # OSM node ids are integers; the engine and the rerouter report edges as ints
S, M, X, Y, N, T = 11, 12, 13, 14, 15, 16


def two_way_road():
    """A two-way east-west road A-B-C: each direction is its own directed edge, as in OSM."""
    g = nx.MultiDiGraph()
    xs = {A: 77.600, B: 77.605, C: 77.610}
    for n, x in xs.items():
        g.add_node(n, x=x, y=LAT)
    for u, v in [(A, B), (B, C)]:
        for a, b in [(u, v), (v, u)]:
            g.add_edge(a, b, 0, highway="primary", length=542.0, travel_time=45.0)
    return g


def test_ping_matches_the_road_in_the_direction_of_travel():
    eng = LiveTrafficEngine(two_way_road())
    mid = 77.6025
    east, _ = eng.match_gps(LAT, mid, heading_deg=90.0, speed_mps=8.0, accuracy_m=10.0)
    west, _ = eng.match_gps(LAT, mid, heading_deg=270.0, speed_mps=8.0, accuracy_m=10.0)
    assert east == (A, B, 0)
    assert west == (B, A, 0)


def test_noisy_and_impossible_pings_are_rejected():
    eng = LiveTrafficEngine(two_way_road())
    noisy = eng.ingest_ping("s1", LAT, 77.6025, speed_mps=8.0, heading_deg=90.0, accuracy_m=100.0)
    too_fast = eng.ingest_ping("s2", LAT, 77.6025, speed_mps=50.0, heading_deg=90.0, accuracy_m=5.0)
    far_away = eng.ingest_ping("s3", LAT + 0.01, 77.6025, speed_mps=8.0, heading_deg=90.0, accuracy_m=5.0)
    assert not noisy["matched"] and not too_fast["matched"] and not far_away["matched"]
    assert eng.live_edge_times(hour=12) == {}


def test_one_car_pinging_many_times_counts_as_one_vehicle():
    """A parked or slow car sending 20 pings must not look like 20 cars in a jam."""
    now = time.time()
    once, many = LiveTrafficEngine(two_way_road()), LiveTrafficEngine(two_way_road())
    once.ingest_ping("car", LAT, 77.6025, speed_mps=2.0, heading_deg=90.0, accuracy_m=5.0, ts=now)
    for i in range(20):
        many.ingest_ping("car", LAT, 77.6025, speed_mps=2.0, heading_deg=90.0, accuracy_m=5.0, ts=now - i)
    e = (A, B, 0)
    assert np.isclose(once.live_edge_times(hour=12)[e], many.live_edge_times(hour=12)[e], rtol=0.02)


def test_more_slow_vehicles_means_more_trust_in_the_jam():
    """Confidence grows with distinct vehicles (full at N_FULL_CONFIDENCE), so 5 slow cars outweigh 1."""
    now = time.time()
    one, five = LiveTrafficEngine(two_way_road()), LiveTrafficEngine(two_way_road())
    one.ingest_ping("car-0", LAT, 77.6025, speed_mps=2.0, heading_deg=90.0, accuracy_m=5.0, ts=now)
    for i in range(int(live_traffic.N_FULL_CONFIDENCE)):
        five.ingest_ping(f"car-{i}", LAT, 77.6025, speed_mps=2.0, heading_deg=90.0, accuracy_m=5.0, ts=now)
    e = (A, B, 0)
    t1, t5 = one.live_edge_times(hour=12)[e], five.live_edge_times(hour=12)[e]
    assert t5 > t1
    assert np.isclose(t5, 542.0 / 2.0, rtol=0.02), "with full confidence the observed speed is used"


def test_injected_jam_appears_as_a_slow_road_and_spills_back_only_behind_it():
    eng = LiveTrafficEngine(two_way_road())
    assert eng.inject_jam([(B, C, 0)], speed_kmh=5.0, n_vehicles=10) == 1
    t = eng.live_edge_times(hour=12)
    assert t[(B, C, 0)] > 300, "542 m at 5 km/h is about 390 s"
    assert (C, B, 0) not in t, "the opposite carriageway is not jammed"


# ---------------- in-trip rerouter ----------------
def junction_router():
    """S -> M -> X, then X -> Y -> T (main road) or X -> N -> T (side road, a little longer)."""
    coords = {S: (77.600, LAT), M: (77.602, LAT), X: (77.604, LAT), Y: (77.610, LAT),
              N: (77.607, LAT + 0.005), T: (77.616, LAT)}
    g = nx.MultiDiGraph()
    for n, (x, y) in coords.items():
        g.add_node(n, x=x, y=y)
    for u, v, length, secs in [(S, M, 217, 20), (M, X, 217, 20), (X, Y, 650, 55), (Y, T, 650, 55),
                               (X, N, 700, 60), (N, T, 1000, 80)]:
        g.add_edge(u, v, 0, highway="primary", length=float(length), travel_time=float(secs))
    r = object.__new__(Router)
    r.g = g
    r.node_ids = np.array(list(coords))
    r.node_lonlat = np.array([coords[n] for n in coords])
    r.zones = lambda _assessed: None
    r._affected = lambda _zones: (set(), set())
    return r, coords


def step(r, coords, live_times, last_reroute_ts=0.0):
    route = [(S, M, 0), (M, X, 0), (X, Y, 0), (Y, T, 0)]
    s_lon, s_lat = coords[S]
    t_lon, t_lat = coords[T]
    return r.navigation_step((s_lat, s_lon), (t_lat, t_lon), route, None, hour=12, live_times=live_times,
                             last_reroute_ts=last_reroute_ts, now_ts=1000.0)


def test_no_switch_is_suggested_when_the_road_ahead_is_clear():
    r, coords = junction_router()
    res = step(r, coords, live_times={})
    assert res["on_route"] and res["status"] == "on_route"
    assert res["recommended_switch"] is None


def test_a_jam_ahead_triggers_a_switch_to_the_side_road():
    r, coords = junction_router()
    res = step(r, coords, live_times={(X, Y, 0): 1500.0})  # main road crawling: 650 m in 25 min
    sw = res["recommended_switch"]
    assert res["status"] == "reroute_suggested" and sw is not None
    assert sw["delta_min"] < 0, "the suggested route must be faster"
    assert [e[:2] for e in sw["edges"]][-2:] == [[X, N], [N, T]]


def test_a_recent_switch_suppresses_a_new_suggestion_unless_it_avoids_flooding():
    """Anti-flapping: within 90 s of the last reroute a merely faster route is not pushed again."""
    r, coords = junction_router()
    res = step(r, coords, live_times={(X, Y, 0): 1500.0}, last_reroute_ts=1000.0 - 30.0)
    assert res["recommended_switch"] is None
    assert res["alternatives"], "the alternative is still listed, only not pushed"
