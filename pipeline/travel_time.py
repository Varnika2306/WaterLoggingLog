"""Realistic Bengaluru travel-time model on top of OSM road segments.

OSM `travel_time` assumes posted limits with empty roads and zero signals (~50 km/h average),
which is ~2x too fast for Bengaluru. This module computes per-edge realistic travel seconds:
  1. Smooth 24-hour congestion multiplier by road class (no abrupt 9 PM / 10 PM step cliffs).
  2. Modest per-junction / traffic-signal delay along arterial segments.
  3. Wet-weather slowdown when rain_mm_h > 0, plus crawl speeds on flooded (amber/red) segments.

Multipliers are urban planning assumptions, not live traffic telemetry.
"""

# Realistic free-flow speed caps (km/h) for Bengaluru road classes so OSM defaults don't
# treat urban arterials like 80 km/h expressways.
MAX_SPEED_KMH = {
    "motorway": 65.0,
    "trunk": 50.0,
    "primary": 42.0,
    "secondary": 36.0,
    "tertiary": 30.0,
}
DEFAULT_MAX_SPEED_KMH = 30.0

# Smooth hourly traffic intensity (0.0 = late night, 1.0 = peak Bengaluru rush hour)
HOURLY_LOAD = [
    0.05, 0.02, 0.00, 0.00, 0.02, 0.10,  # 00-05
    0.25, 0.50, 0.85, 1.00, 0.95, 0.75,  # 06-11
    0.65, 0.65, 0.65, 0.70, 0.80, 0.95,  # 12-17
    1.00, 1.00, 0.88, 0.65, 0.35, 0.15,  # 18-23
]

# Slowdown range (night_mult, peak_mult) interpolated smoothly by HOURLY_LOAD[hour]
TYPICAL_SLOWDOWN = {
    "motorway":  (1.08, 1.65),
    "trunk":     (1.15, 2.00),
    "primary":   (1.18, 2.15),
    "secondary": (1.18, 2.25),
    "tertiary":  (1.15, 1.95),
}
DEFAULT_SLOWDOWN = (1.15, 1.95)

# Average signal/junction delay per arterial edge (seconds): night -> peak
JUNCTION_DELAY_NIGHT_S = 2.0
JUNCTION_DELAY_PEAK_S = 8.0

# Flooded segment travel multipliers (applied only to segments actually traversed)
AMBER_TRAVERSAL_MULT = 1.65
RED_TRAVERSAL_MULT = 2.50

RANGE_LOW, RANGE_HIGH = 0.88, 1.22


def now_hour():
    """Current hour in Bengaluru (Asia/Kolkata), whatever the server's own timezone is."""
    from datetime import datetime, timedelta, timezone
    return datetime.now(timezone(timedelta(hours=5, minutes=30))).hour


def period(hour):
    """0 = night (22-6), 1 = midday, 2 = peak (8-11 and 17-21). Kept for compatibility."""
    h = int(hour) % 24
    if h >= 22 or h < 6:
        return 0
    if 8 <= h < 11 or 17 <= h < 21:
        return 2
    return 1


def _road_kind(highway):
    if isinstance(highway, (list, tuple)):
        highway = highway[0] if highway else ""
    return str(highway or "").replace("_link", "")


def slowdown(highway, hour):
    """Smooth time-of-day slow-down factor for one road segment."""
    h = int(hour) % 24
    load = HOURLY_LOAD[h]
    lo, hi = TYPICAL_SLOWDOWN.get(_road_kind(highway), DEFAULT_SLOWDOWN)
    return lo + (hi - lo) * load


def rain_factor(rain_mm_h):
    """Wet-weather speed reduction: 1.0 when dry, up to 1.20 in heavy rain (>= 50 mm/h)."""
    r = max(0.0, float(rain_mm_h or 0.0))
    if r <= 0.5:
        return 1.0
    return 1.0 + min(0.20, 0.20 * (r / 50.0) ** 0.7)


def edge_seconds(d, hour, rain_mm_h=0.0, is_slow=False, is_heavy=False, live_s=None):
    """Realistic travel seconds for one graph edge dict `d` (uses fused `live_s` when available)."""
    if live_s is not None and live_s > 0:
        t = float(live_s)
    else:
        kind = _road_kind(d.get("highway"))
        length_m = max(0.0, float(d.get("length", 0.0)))
        raw_t = max(0.0, float(d.get("travel_time", 0.0)))
        # Cap unrealistic OSM speeds to Bengaluru urban ceilings
        max_mps = MAX_SPEED_KMH.get(kind, DEFAULT_MAX_SPEED_KMH) / 3.6
        base_t = max(raw_t, length_m / max_mps) if length_m > 0 else raw_t

        h = int(hour) % 24
        load = HOURLY_LOAD[h]
        t = base_t * slowdown(kind, h)
        # Add modest junction/signal delay on non-motorway segments
        if kind != "motorway" and length_m >= 40.0:
            t += JUNCTION_DELAY_NIGHT_S + (JUNCTION_DELAY_PEAK_S - JUNCTION_DELAY_NIGHT_S) * load

        t *= rain_factor(rain_mm_h)
    if is_heavy:
        t *= RED_TRAVERSAL_MULT
    elif is_slow:
        t *= AMBER_TRAVERSAL_MULT
    return t


def typical_minutes(g, edges, hour, rain_mm_h=0.0, slow=frozenset(), heavy=frozenset(), live_times=None):
    """(free_flow_min, typical_min, low_min, high_min) for a list of (u, v, key) edges."""
    free = typical = 0.0
    for e in edges:
        d = g.edges[e]
        free += max(0.0, float(d.get("travel_time", 0.0)))
        live_s = live_times.get(e) if live_times else None
        typical += edge_seconds(
            d, hour, rain_mm_h=rain_mm_h, is_slow=(e in slow), is_heavy=(e in heavy), live_s=live_s
        )
    free, typical = free / 60.0, typical / 60.0
    return free, typical, typical * RANGE_LOW, typical * RANGE_HIGH
