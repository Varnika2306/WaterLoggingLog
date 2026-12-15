"""Spread drivers over several safe routes, so the detour does not become the new jam.

The Phase 2 review pointed out that sending everyone on the same flood-free route just moves the
congestion there. So the router offers up to three different safe routes (pipeline/routing.py,
Router.alternatives) and this module decides what share of drivers to send on each.

Model (the standard one in traffic assignment):
  - Each road segment slows down as more cars use it: the BPR curve
        t = t0 * (1 + 0.15 * (flow / capacity) ** 4)
    (US Bureau of Public Roads). t0 is the free-flow time from OSM speeds; capacity comes from the
    segment's lanes (OSM `lanes`, else a default for its road type) times a per-lane flow for its type.
  - The split is a Wardrop user equilibrium: every route that is used takes the same time, and no
    driver could arrive sooner by switching. Found by the method of successive averages. Segments shared
    by two routes count both routes' drivers.

Simplifications, stated on the dashboard: only the drivers making this trip are counted (no background
traffic), capacities are planning values, not measured counts, and segments shared by every option
(near the start and end) are left at free-flow, since real trips start across an area, not at one point.
"""
import numpy as np

BPR_ALPHA, BPR_BETA = 0.15, 4
# The BPR curve is calibrated around capacity: (flow/capacity)^4 grows without bound, so one undersized
# segment asked to carry five times its capacity came out ~90x slower and a 13 km trip took 25 hours.
# Beyond v/c 1.5 the curve says nothing useful, so the ratio is clamped there (worst case 1.76x free flow).
MAX_V_C = 1.5
# vehicles per hour per lane, and total lanes when OSM has no `lanes` tag (Indian urban planning values)
LANE_FLOW = {"motorway": 1900, "trunk": 1800, "primary": 1500, "secondary": 1200, "tertiary": 900}
DEFAULT_LANES = {"motorway": 4, "trunk": 4, "primary": 4, "secondary": 2, "tertiary": 2}
LINK_FLOW, LINK_LANES = 1200, 1
ITERATIONS = 400


def _kind(d):
    hw = d.get("highway", "tertiary")
    hw = hw[0] if isinstance(hw, list) else str(hw)
    return hw


def _lanes(d, kind):
    raw = d.get("lanes")
    if isinstance(raw, list):
        raw = max(raw, key=lambda x: float(x) if str(x).replace(".", "").isdigit() else 0)
    try:
        total = float(raw)
    except (TypeError, ValueError):
        total = LINK_LANES if kind.endswith("_link") else DEFAULT_LANES.get(kind, 2)
    oneway = str(d.get("oneway", "False")) == "True"
    return max(1.0, total if oneway else total / 2)  # lanes in this direction


def capacity(d):
    """Vehicles per hour one way on a road segment."""
    kind = _kind(d)
    flow = LINK_FLOW if kind.endswith("_link") else LANE_FLOW.get(kind, 900)
    return flow * _lanes(d, kind)


def split(g, routes, demand, edge_t0=None):
    """routes: list of edge lists [(u, v, key), ...]; demand: drivers per hour making this trip.
    edge_t0: optional dict {edge: baseline_seconds} (e.g. time-of-day + weather edge seconds).
    Returns shares (sum 1), each route's minutes at the split, and the minutes if everyone took route 0."""
    edges = sorted({e for r in routes for e in r})
    idx = {e: i for i, e in enumerate(edges)}
    inc = np.zeros((len(routes), len(edges)))
    for i, r in enumerate(routes):
        for e in r:
            inc[i, idx[e]] = 1
    if edge_t0 is not None:
        t0 = np.array([edge_t0.get(e, g.edges[e]["travel_time"]) for e in edges])
    else:
        t0 = np.array([g.edges[e]["travel_time"] for e in edges])
    cap = np.array([capacity(g.edges[e]) for e in edges])
    # Segments every option uses (around the start and end points) carry the same load whatever the
    # split, and real trips start across a neighbourhood, not at one point: they stay at free-flow.
    # With a single route there is no split to protect, so the whole trip congests: otherwise the
    # demand setting would do nothing whenever the router found only one safe route.
    congestible = inc.sum(axis=0) < len(routes) if len(routes) > 1 else np.ones(len(edges), dtype=bool)

    def times(shares):
        flow = demand * shares @ inc
        v_c = np.clip(flow / cap, 0.0, MAX_V_C)
        return inc @ (t0 * (1 + congestible * BPR_ALPHA * v_c ** BPR_BETA))

    shares = np.zeros(len(routes))
    shares[0] = 1.0
    all_on_first = times(shares)[0]
    if demand > 0 and len(routes) > 1:
        for n in range(1, ITERATIONS + 1):
            best = np.zeros(len(routes))
            best[np.argmin(times(shares))] = 1.0
            shares += (best - shares) / (n + 1)
    return shares, times(shares) / 60, all_on_first / 60
