"""Spread drivers over several safe routes, so the detour does not become the new jam.

The Phase 2 review pointed out that sending everyone on the same flood-free route just moves the
congestion there. So the router offers up to three different safe routes (pipeline/routing.py,
Router.alternatives) and this module decides what share of drivers to send on each.

Model (a bounded-share traffic assignment):
  - Each road segment slows down as more cars use it: the BPR curve
        t = t0 * (1 + 0.15 * (flow / capacity) ** 4)
    (US Bureau of Public Roads). t0 is the free-flow time from OSM speeds; capacity comes from the
    segment's lanes (OSM `lanes`, else a default for its road type) times a per-lane flow for its type.
  - The initial split is a Wardrop user equilibrium, found by the method of successive averages. A
    configurable maximum route share can then reserve some demand for other practical alternatives.
    Segments shared by two routes count both routes' drivers.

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
# The max-route-share cap applies only when the busiest route is busy (v/c >= 0.7, "amber" on the map)
# and capping keeps every used route within 10% of the equilibrium time (see _maybe_cap).
CAP_MIN_VC = 0.7
CAP_SLACK = 0.10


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


def split(g, routes, demand, edge_t0=None, congestion_scale=1.0, max_route_share=0.8):
    """routes: list of edge lists [(u, v, key), ...]; demand: drivers per hour making this trip.
    edge_t0: optional dict {edge: baseline_seconds} (e.g. time-of-day + weather edge seconds).
    max_route_share: cap on any route's share when multiple routes are available.
    Returns shares (sum 1), route minutes, and the minutes if everyone took route 0."""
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
        return inc @ (t0 * (1 + congestible * BPR_ALPHA * congestion_scale * v_c ** BPR_BETA))

    shares = np.zeros(len(routes))
    shares[0] = 1.0
    all_on_first = times(shares)[0]
    if demand > 0 and len(routes) > 1:
        for n in range(1, ITERATIONS + 1):
            best = np.zeros(len(routes))
            best[np.argmin(times(shares))] = 1.0
            shares += (best - shares) / (n + 1)
        if max_route_share < 1 and shares.max() > max_route_share:
            shares = _maybe_cap(shares, max_route_share, times, inc, cap, congestible, demand)
    return shares, times(shares) / 60, all_on_first / 60


def _maybe_cap(shares, max_route_share, times, inc, cap, congestible, demand):
    """Apply the route-share cap only where it helps. Capping an uncongested route just sends drivers
    to a slower road (with 50 drivers, 10 were moved to a route 10 min slower), so the cap applies only
    when (1) the busiest route's own roads are at least CAP_MIN_VC full and (2) after capping, nobody's
    route is more than CAP_SLACK slower than the slowest route in use at the equilibrium."""
    busiest = int(np.argmax(shares))
    flow = demand * shares @ inc
    own = inc[busiest].astype(bool) & congestible
    vc = float((flow[own] / cap[own]).max()) if own.any() else 0.0
    if vc < CAP_MIN_VC:
        return shares
    eq_times = times(shares)
    capped = _cap_route_shares(shares, max_route_share, eq_times)
    cap_times = times(capped)
    if cap_times[capped > 1e-9].max() > eq_times[shares > 1e-9].max() * (1 + CAP_SLACK):
        return shares
    return capped


def _cap_route_shares(shares, max_route_share, route_times):
    """Project equilibrium shares onto a capped simplex, preferring faster unused routes."""
    if not 0 < max_route_share <= 1:
        raise ValueError("max_route_share must be greater than 0 and at most 1")
    shares = np.asarray(shares, dtype=float)
    if len(shares) * max_route_share < 1:
        raise ValueError("max_route_share is too small for the number of routes")

    projected = np.zeros_like(shares)
    active = np.ones(len(shares), dtype=bool)
    remaining = 1.0
    while active.any():
        indexes = np.flatnonzero(active)
        weights = shares[indexes]
        if weights.sum() <= 0:
            weights = 1.0 / np.maximum(route_times[indexes], 1e-9)
        candidates = remaining * weights / weights.sum()
        over_limit = candidates > max_route_share
        if not over_limit.any():
            projected[indexes] = candidates
            break
        capped = indexes[over_limit]
        projected[capped] = max_route_share
        active[capped] = False
        remaining -= len(capped) * max_route_share
    return projected


def allocate_vehicles(demand, shares):
    """Convert final route shares into integer vehicle counts that sum to demand."""
    demand = int(demand)
    if demand < 0:
        raise ValueError("demand must be non-negative")
    shares = np.asarray(shares, dtype=float)
    if shares.ndim != 1 or not len(shares) or not np.isfinite(shares).all() or (shares < 0).any():
        raise ValueError("shares must be a non-empty vector of finite, non-negative values")
    total = shares.sum()
    if total <= 0:
        raise ValueError("shares must have a positive sum")

    exact_counts = shares / total * demand
    counts = np.floor(exact_counts).astype(int)
    remainder = demand - int(counts.sum())
    if remainder:
        order = np.argsort(-(exact_counts - counts), kind="stable")
        counts[order[:remainder]] += 1
    return counts


def route_vc(g, routes, vehicle_counts):
    """Maximum volume/capacity ratio on each route, using assigned integer vehicles/hour.
    Segments every route shares (around the start and end) are left out when there is more than one
    route: they carry everyone whatever the split, so including them coloured every route, even one
    with no vehicles, by the busiest shared street."""
    edge_flows = {}
    for route, vehicles in zip(routes, vehicle_counts):
        for edge in set(route):
            edge_flows[edge] = edge_flows.get(edge, 0) + int(vehicles)
    shared = set.intersection(*(set(r) for r in routes)) if len(routes) > 1 else set()
    return np.array([
        max((edge_flows[edge] / capacity(g.edges[edge]) for edge in set(route) - shared), default=0.0)
        for route in routes
    ])


def congestion_status(congestion_index):
    """Color bands for route-level congestion, with congestion_index = v/c × scenario scale."""
    if congestion_index >= 1.0:
        return "red"
    if congestion_index >= 0.7:
        return "amber"
    return "green"
