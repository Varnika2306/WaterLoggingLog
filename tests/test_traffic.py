"""Traffic-assignment checks on tiny synthetic graphs (no OSM download).

Run: python -m pytest tests/test_traffic.py
"""
import os
import sys

import networkx as nx
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline import traffic  # noqa: E402


def line(n=4, lanes="4", seconds=90.0):
    """A straight four-lane arterial of `n` one-km segments, 90 s each free-flow."""
    g = nx.MultiDiGraph()
    for i in range(n + 1):
        g.add_node(i, x=77.50 + i * 0.01, y=12.90)
    for i in range(n):
        g.add_edge(i, i + 1, 0, highway="primary", length=1000.0, travel_time=seconds, lanes=lanes)
    return g


def test_single_route_congests_with_demand():
    """The bug the QA pass found: with one safe route the demand setting changed nothing."""
    g = line()
    route = [(i, i + 1, 0) for i in range(4)]
    _, free, _ = traffic.split(g, [route], 0)
    _, rush, _ = traffic.split(g, [route], 4500)
    assert rush[0] > free[0] * 1.02, f"demand had no effect: {free[0]:.2f} -> {rush[0]:.2f} min"
    assert rush[0] < free[0] * 6, f"congestion exploded: {rush[0]:.1f} min for a 4 km trip"


def test_single_route_keeps_all_drivers_on_it():
    g = line()
    route = [(i, i + 1, 0) for i in range(4)]
    shares, mins, all_first = traffic.split(g, [route], 2500)
    assert np.isclose(shares.sum(), 1.0) and shares[0] == 1.0
    assert np.isclose(all_first, mins[0])


def test_zero_demand_is_free_flow():
    g = line()
    route = [(i, i + 1, 0) for i in range(4)]
    _, mins, _ = traffic.split(g, [route], 0)
    assert np.isclose(mins[0], 6.0, atol=1e-6)  # 4 x 90 s


def test_two_routes_share_out_and_never_report_less_than_free_flow():
    g = line()
    g.add_edge(1, 4, 0, highway="secondary", length=2000.0, travel_time=200.0, lanes="2")
    r1 = [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 4, 0)]
    r2 = [(0, 1, 0), (1, 4, 0), (3, 4, 0)]
    shares, mins, all_first = traffic.split(g, [r1, r2], 2500)
    assert np.isclose(shares.sum(), 1.0)
    assert (mins >= 6.0 - 1e-9).all(), mins
    assert all_first >= 6.0 - 1e-9


def test_more_demand_never_means_less_time():
    g = line()
    route = [(i, i + 1, 0) for i in range(4)]
    times = [traffic.split(g, [route], d)[1][0] for d in (0, 500, 1500, 2500, 4500)]
    assert all(b >= a - 1e-9 for a, b in zip(times, times[1:])), times


def test_congestion_stays_inside_the_bpr_calibration():
    """Unbounded (flow/capacity)^4 made a 13 km trip report 25 hours; the ratio is clamped at MAX_V_C."""
    g = line()
    route = [(i, i + 1, 0) for i in range(4)]
    _, free, _ = traffic.split(g, [route], 0)
    _, jam, _ = traffic.split(g, [route], 10000)
    ceiling = free[0] * (1 + traffic.BPR_ALPHA * traffic.MAX_V_C ** traffic.BPR_BETA)
    assert jam[0] <= ceiling + 1e-6, f"{jam[0]:.2f} min exceeds the {ceiling:.2f} min ceiling"
    assert jam[0] > free[0], "some congestion must remain at the maximum demand"


def test_heavier_simulated_traffic_increases_route_time():
    g = line()
    route = [(i, i + 1, 0) for i in range(4)]
    _, typical, _ = traffic.split(g, [route], 2500, congestion_scale=1.0)
    _, heavy, _ = traffic.split(g, [route], 2500, congestion_scale=1.5)
    assert heavy[0] > typical[0]


def test_vehicle_assignments_are_integer_and_sum_to_demand():
    counts = traffic.allocate_vehicles(10, np.array([0.333, 0.333, 0.334]))
    assert counts.tolist() == [3, 3, 4]
    assert counts.sum() == 10


def test_zero_demand_assigns_no_vehicles():
    assert traffic.allocate_vehicles(0, np.array([0.6, 0.4])).tolist() == [0, 0]


def test_default_route_share_cap_distributes_demand_when_alternatives_exist():
    g = nx.MultiDiGraph()
    for node in range(4):
        g.add_node(node, x=77.50 + node * 0.01, y=12.90)
    g.add_edge(0, 1, 0, highway="primary", length=1000.0, travel_time=60.0, lanes="4")
    g.add_edge(1, 3, 0, highway="primary", length=1000.0, travel_time=60.0, lanes="4")
    g.add_edge(0, 2, 0, highway="secondary", length=1000.0, travel_time=180.0, lanes="2")
    g.add_edge(2, 3, 0, highway="secondary", length=1000.0, travel_time=180.0, lanes="2")
    routes = [[(0, 1, 0), (1, 3, 0)], [(0, 2, 0), (2, 3, 0)]]

    shares, _, _ = traffic.split(g, routes, 100, max_route_share=0.8)
    uncapped, _, _ = traffic.split(g, routes, 100, max_route_share=1.0)

    assert np.isclose(shares.sum(), 1)
    assert shares.max() <= 0.8 + 1e-9
    assert (shares > 0).all()
    assert uncapped[0] > 0.99


def test_congestion_status_uses_vc_color_bands():
    assert traffic.congestion_status(0.6) == "green"
    assert traffic.congestion_status(0.7) == "amber"
    assert traffic.congestion_status(1.0) == "red"


def test_route_vc_reflects_assigned_vehicles_and_segment_capacity():
    g = nx.MultiDiGraph()
    g.add_edge(0, 1, 0, highway="primary", length=1000.0, travel_time=60.0, lanes="2")
    g.add_edge(2, 3, 0, highway="secondary", length=1000.0, travel_time=60.0, lanes="2")
    routes = [[(0, 1, 0)], [(2, 3, 0)]]

    vc = traffic.route_vc(g, routes, [1500, 600])

    assert np.allclose(vc, [1.0, 0.5])
