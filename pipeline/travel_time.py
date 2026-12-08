"""Typical-traffic travel time on top of OSM free-flow time.

OSM speeds are posted limits, so the router's raw `travel_time` is the time with an empty road and
no signals. In Bengaluru that gives ~40 km/h trips that really take about twice as long at peak.
This module multiplies each segment's free-flow time by a typical slow-down for its road type and
the hour of day, and turns the total into a range.

The multipliers are planning assumptions (typical Bengaluru urban patterns), NOT measured or live
traffic. Replace TYPICAL_SLOWDOWN with numbers from a traffic source when one is available.
"""

# slow-down factor (typical time / free-flow time) by road type, for each period of the day
TYPICAL_SLOWDOWN = {
    #             night  midday  peak
    "motorway":  (1.05, 1.25, 1.50),
    "trunk":     (1.10, 1.45, 1.80),
    "primary":   (1.10, 1.55, 1.90),
    "secondary": (1.10, 1.60, 2.00),
    "tertiary":  (1.05, 1.45, 1.70),
}
DEFAULT_SLOWDOWN = (1.05, 1.45, 1.70)
RANGE_LOW, RANGE_HIGH = 0.85, 1.25   # shown range around the typical time


def now_hour():
    """Current hour in Bengaluru (Asia/Kolkata), whatever the server's own timezone is."""
    from datetime import datetime, timedelta, timezone
    return datetime.now(timezone(timedelta(hours=5, minutes=30))).hour


def period(hour):
    """0 = night (22-6), 1 = midday, 2 = peak (8-11 and 17-21). Hour is 0-23 local time."""
    h = int(hour) % 24
    if h >= 22 or h < 6:
        return 0
    if 8 <= h < 11 or 17 <= h < 21:
        return 2
    return 1


def slowdown(highway, hour):
    """Slow-down factor for one road segment. `highway` may be an OSM list; links use their parent type."""
    if isinstance(highway, (list, tuple)):
        highway = highway[0] if highway else ""
    kind = str(highway or "").replace("_link", "")
    return TYPICAL_SLOWDOWN.get(kind, DEFAULT_SLOWDOWN)[period(hour)]


def typical_minutes(g, edges, hour):
    """(free_flow_min, typical_min, low_min, high_min) for a list of (u, v, key) edges."""
    free = typical = 0.0
    for e in edges:
        d = g.edges[e]
        t = max(0.0, float(d.get("travel_time", 0.0)))
        free += t
        typical += t * slowdown(d.get("highway"), hour)
    free, typical = free / 60.0, typical / 60.0
    return free, typical, typical * RANGE_LOW, typical * RANGE_HIGH
