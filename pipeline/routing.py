"""Flood-aware routing on the OSM arterial road graph (OSMnx + NetworkX, offline, no API key).

Red and amber hotspots are no-go zones for offered routes: every road segment touching either is
removed from safe alternatives. The usual route is assessed internally for comparison, with amber
segments assigned AMBER_PENALTY. Zone radius defaults to RED_RADIUS_M / AMBER_RADIUS_M and can be
replaced per hotspot by the standing-water extent measured on the field visit.

On ML days (live forecast with the ML model, or a replay day), pipeline/street_risk.py adds the Stage 1
flood-prone streets. Routes avoid all flagged red and amber segments; if no practical dry route exists,
the router returns no safe alternative rather than sending travelers through risk.
"""
import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely.ops import transform as shp_transform

import config
from pipeline import osm
from pipeline import travel_time

RED_RADIUS_M = 180
AMBER_RADIUS_M = 140
AMBER_PENALTY = 3.0
# Multi-factor generalized cost: combines travel time + distance/fuel so high-speed ring-road
# loops don't look "cheap". At ~12 km/L and ₹102/L petrol (~₹8.5/km) vs ~₹6/min value of time,
# 1 extra km costs ~1.4 equivalent minutes (84 s/km).
FUEL_L_PER_KM = 1.0 / 12.0   # typical Bengaluru urban car (~12 km/L)
FUEL_INR_PER_L = 102.0       # Bengaluru petrol price (₹/L)
DIST_COST_S_PER_M = 0.084    # 84 s per km (~1.4 min/km equivalent fuel + wear cost)

# Alternative routes for spreading traffic (Router.alternatives)
MAX_OPTIONS = 3
ALT_TRIES = 10
ALT_PENALTY = 1.45
MAX_OVERLAP = 0.65
MAX_ALT_SLOWDOWN = 1.35      # alternative B/C must stay within 1.35x of best safe route (time & km)
MAX_DETOUR_KM_RATIO = 1.45   # never detour more than +45% distance (or +3 km on short trips)
MAX_DETOUR_KM_SLACK = 3.0
MAX_DETOUR_MIN_RATIO = 1.50  # never detour more than +50% time (or +6 min on short trips)
MAX_DETOUR_MIN_SLACK = 6.0
# Closure policy (see route()): trip ends are never closed, only slowed; Medium-ward Stage 1 street
# spots are closed or only slowed. Chosen from the 19 May 2025 storm-day stress test.
OPEN_TRIP_ENDS = True
CLOSE_MEDIUM_WARD_STREETS = True
FALLBACK_RED_PENALTY = 3.5   # soft-penalty cost when hard-blocking forces an unreasonable detour

# Preset places for the demo (lat, lon)
PLACES = {
    "RV College of Engineering": (12.9237, 77.4987),
    "Koramangala (Forum)": (12.9346, 77.6115),
    "HSR Layout": (12.9116, 77.6474),
    "Marathahalli": (12.9592, 77.6974),
    "Whitefield (ITPL)": (12.9868, 77.7370),
    "Electronic City": (12.8452, 77.6602),
    "MG Road metro": (12.9755, 77.6066),
    "Majestic (KSR station)": (12.9781, 77.5697),
    "Jayanagar 4th Block": (12.9250, 77.5838),
    "Indiranagar 100 ft Rd": (12.9784, 77.6408),
    "Hebbal": (13.0450, 77.5900),
    "Yelahanka": (13.1007, 77.5963),
    "Manyata Tech Park": (13.0475, 77.6206),
}

_to_utm = Transformer.from_crs("EPSG:4326", config.CRS_METRIC, always_xy=True).transform


class Router:
    def __init__(self):
        self.g = osm.roads()
        nodes = ox.graph_to_gdfs(self.g, edges=False)
        self.node_ids = nodes.index.to_numpy()
        self.node_lonlat = nodes[["x", "y"]].to_numpy()
        edges = ox.graph_to_gdfs(self.g, nodes=False)
        self.edges = edges[["geometry", "travel_time", "length"]].to_crs(config.CRS_METRIC)

    def nearest_node(self, lat, lon):
        dx = (self.node_lonlat[:, 0] - lon) * np.cos(np.radians(lat))
        dy = self.node_lonlat[:, 1] - lat
        return self.node_ids[np.argmin(dx * dx + dy * dy)]

    def snap_distance_m(self, lat, lon):
        """Metres from (lat, lon) to the nearest road-graph node. Far from every road means no honest route."""
        dx = (self.node_lonlat[:, 0] - lon) * np.cos(np.radians(lat))
        dy = self.node_lonlat[:, 1] - lat
        return float(np.sqrt(np.min(dx * dx + dy * dy))) * 111_320.0

    def zones(self, assessed):
        """Circular flood zones (UTM) around red and amber hotspots."""
        rows = []
        for h in assessed.itertuples():
            if h.status not in ("red", "amber"):
                continue
            r = RED_RADIUS_M if h.status == "red" else AMBER_RADIUS_M
            x, y = _to_utm(h.lon, h.lat)
            rows.append({"id": h.id, "name": h.name, "status": h.status, "geometry": Point(x, y).buffer(r)})
        return gpd.GeoDataFrame(rows, geometry="geometry", crs=config.CRS_METRIC) if rows else None

    def _affected(self, zones):
        if zones is None:
            return set(), set()
        hit = gpd.sjoin(self.edges, zones[["geometry", "status"]], predicate="intersects")
        blocked = set(hit[hit.status == "red"].index)
        slow = set(hit[hit.status == "amber"].index) - blocked
        return blocked, slow

    def _edge_base_cost(self, d, hour=None, rain_mm_h=0.0, live_s=None):
        """Generalized time + fuel/distance cost in equivalent seconds. Time is the live GPS travel time
        of the segment when vehicles reported it recently (pipeline/live_traffic.py), otherwise the
        time-of-day + rain estimate (pipeline/travel_time.py)."""
        h = travel_time.now_hour() if hour is None else hour
        seconds = travel_time.edge_seconds(d, h, rain_mm_h=rain_mm_h, live_s=live_s)
        return seconds + d["length"] * DIST_COST_S_PER_M

    def _best_key(
        self, u, v, blocked=frozenset(), slow=frozenset(), heavy=frozenset(), extra=None,
        hour=None, rain_mm_h=0.0, live_times=None,
    ):
        """(key, weight) of the parallel segment u->v the router would drive on, or (None, None) if all are blocked.
        The single rule for choosing between parallel segments: _path, _edges and _describe all use it, so the
        km, minutes and flood flags we report belong to the segment the path really takes."""
        best_k, best = None, None
        for k, d in self.g[u][v].items():
            e = (u, v, k)
            if e in blocked:
                continue
            risk_mult = FALLBACK_RED_PENALTY if e in heavy else AMBER_PENALTY if e in slow else 1.0
            live_s = live_times.get(e) if live_times else None
            w = self._edge_base_cost(d, hour, rain_mm_h, live_s=live_s) * risk_mult
            if extra:
                w *= extra.get(e, 1.0)
            if best is None or w < best:
                best_k, best = k, w
        return best_k, best

    def _path(
        self, s, t, blocked=frozenset(), slow=frozenset(), heavy=frozenset(), extra=None,
        hour=None, rain_mm_h=0.0, live_times=None,
    ):
        """Lowest generalized-cost path (time + fuel/distance + flood risk) avoiding `blocked`."""
        def weight(u, v, data):
            return self._best_key(
                u, v, blocked, slow, heavy, extra, hour=hour, rain_mm_h=rain_mm_h, live_times=live_times
            )[1]  # None hides the edge from Dijkstra

        try:
            return nx.shortest_path(self.g, s, t, weight=weight)
        except nx.NetworkXNoPath:
            return None

    def _describe(self, path, zones, street=None, ctx=None, hour=None, rain_mm_h=0.0, slow=frozenset(), blocked=frozenset(),
                  live_times=None):
        """ctx: (blocked, slow, heavy) the path was found with, so parallel segments resolve the same way.
        hour, rain_mm_h, slow, blocked: inputs for the typical-traffic time of the route."""
        coords, length, time = [], 0.0, 0.0
        street_hits = {}
        h = travel_time.now_hour() if hour is None else hour
        edges = self._edges(path, *(ctx or ()), hour=h, rain_mm_h=rain_mm_h, live_times=live_times)
        for (u, v, k) in edges:
            d = self.g[u][v][k]
            if street and (u, v, k) in street["edge_ward"]:
                status = "red" if (u, v, k) in street["blocked"] else "amber" if (u, v, k) in street["slow"] else None
                if status:
                    ward = street["edge_ward"][(u, v, k)]
                    street_hits[ward] = "red" if "red" in (status, street_hits.get(ward)) else status
            length += d["length"]
            time += d["travel_time"]
            seg = list(d["geometry"].coords) if "geometry" in d else [
                (self.g.nodes[u]["x"], self.g.nodes[u]["y"]), (self.g.nodes[v]["x"], self.g.nodes[v]["y"])]
            coords.extend(seg if not coords else seg[1:])
        crosses = []
        if zones is not None and len(coords) > 1:
            line = shp_transform(_to_utm, LineString(coords))
            crosses = [f"{z.name} ({z.status})" for z in zones.itertuples() if line.intersects(z.geometry)]
        crosses += [f"Flood-prone streets, {w} ({s})" for w, s in street_hits.items()]
        km = length / 1000
        free, minutes, low, high = travel_time.typical_minutes(
            self.g, edges, h, rain_mm_h=rain_mm_h, slow=slow, heavy=blocked, live_times=live_times
        )
        fuel_l = km * FUEL_L_PER_KM
        return {
            "latlon": [(lat, lon) for lon, lat in coords],
            "km": km,
            "min": minutes,
            "min_free": free,
            "min_low": low,
            "min_high": high,
            "fuel_l": round(fuel_l, 2),
            "fuel_inr": round(fuel_l * FUEL_INR_PER_L),
            "crosses": crosses,
            "edges": edges,
        }

    def _edges(
        self, path, blocked=frozenset(), slow=frozenset(), heavy=frozenset(), extra=None,
        hour=None, rain_mm_h=0.0, live_times=None,
    ):
        """The (u, v, key) segments a node path uses (same choice between parallel segments as _path)."""
        out = []
        for u, v in zip(path[:-1], path[1:]):
            k, _ = self._best_key(
                u, v, blocked, slow, heavy, extra, hour=hour, rain_mm_h=rain_mm_h, live_times=live_times
            )
            if k is None:  # every parallel segment blocked: the path was built with heavy/soft rules, take the cheapest
                k = min(
                    self.g[u][v],
                    key=lambda k_: self._edge_base_cost(self.g[u][v][k_], hour, rain_mm_h),
                )
            out.append((u, v, k))
        return out

    def _within_detour_cap(self, km, minutes, usual_km, usual_min):
        """Reject absurd city-circumference detours relative to the usual route."""
        max_km = max(usual_km * MAX_DETOUR_KM_RATIO, usual_km + MAX_DETOUR_KM_SLACK)
        max_min = max(usual_min * MAX_DETOUR_MIN_RATIO, usual_min + MAX_DETOUR_MIN_SLACK)
        return km <= max_km and minutes <= max_min

    def alternatives(
        self, s, t, blocked, slow, heavy=frozenset(), usual_km=None, usual_min=None,
        enforce_usual_cap=True, max_options=MAX_OPTIONS, hour=None, rain_mm_h=0.0, live_times=None,
    ):
        """Up to max_options practical safe routes that differ from each other, best first.
        Every kept route must satisfy BOTH distance and time detour caps relative to the usual
        route and relative to the best safe route, preventing city-circumference loops. When
        enforce_usual_cap is false, search for safe routes beyond the practical detour cap."""
        kept, extra = [], {}
        for _ in range(ALT_TRIES):
            path = self._path(s, t, blocked, slow, heavy, extra, hour, rain_mm_h, live_times)
            if path is None:
                break
            edges = self._edges(path, blocked, slow, heavy, extra, hour, rain_mm_h, live_times)
            length = {e: self.g.edges[e]["length"] for e in edges}
            km = sum(length.values()) / 1000.0
            minutes = sum(self._free_or_live(e, live_times) for e in edges) / 60.0
            total = sum(length.values()) or 1.0

            within_usual = (
                not enforce_usual_cap
                or usual_km is None
                or usual_min is None
                or self._within_detour_cap(km, minutes, usual_km, usual_min)
            )
            within_best = (
                not kept
                or (
                    minutes <= MAX_ALT_SLOWDOWN * kept[0][1]
                    and km <= MAX_ALT_SLOWDOWN * kept[0][2]
                    and all(
                        sum(l for e, l in length.items() if e in k_edges) / total <= MAX_OVERLAP
                        for _, _, _, k_edges in kept
                    )
                )
            )
            if within_usual and within_best:
                kept.append((path, minutes, km, set(edges)))
                if len(kept) == max_options:
                    break
            elif enforce_usual_cap and not kept and not within_usual:
                # The shortest dry detour exceeds the sanity cap; do not relax the safety closures.
                break
            for e in edges:
                extra[e] = extra.get(e, 1.0) * ALT_PENALTY
        return [p for p, _, _, _ in kept]

    def route(self, origin, dest, assessed, street=None, hour=None, rain_mm_h=0.0, max_options=MAX_OPTIONS,
              live_times=None):
        """origin/dest: (lat, lon). Returns the usual route and up to max_options dry alternatives.
        street: optional {"blocked", "slow", "edge_ward"} from pipeline.street_risk, added to the
        hotspot zones (ML mode: flood-prone streets in High wards blocked, in Medium wards slowed).
        If practical detour caps exclude all safe routes, retries without those caps."""
        s, t = self.nearest_node(*origin), self.nearest_node(*dest)
        zones = self.zones(assessed)
        red_blocked, hotspot_amber = self._affected(zones)
        street_amber = set()
        if street:
            red_blocked = red_blocked | street["blocked"]
            street_amber = set(street["slow"]) - red_blocked
        hotspot_amber = hotspot_amber - red_blocked
        # Closed for every offered alternative: red zones, amber hotspot zones and (when
        # CLOSE_MEDIUM_WARD_STREETS) the Stage 1 flood-prone streets in Medium-risk wards.
        closed = red_blocked | hotspot_amber | (street_amber if CLOSE_MEDIUM_WARD_STREETS else set())
        slow = hotspot_amber | street_amber
        # A trip cannot avoid the street it starts or ends on: closing those made every route to a
        # destination next to a flagged spot "unsafe". They are slowed and still flagged instead.
        if OPEN_TRIP_ENDS:
            ends = set(self.g.out_edges(s, keys=True)) | set(self.g.in_edges(t, keys=True))
            slow = slow | (closed & ends)
            closed = closed - ends
        unsafe = closed
        blocked = closed

        h = travel_time.now_hour() if hour is None else hour
        usual = self._path(s, t, hour=h, rain_mm_h=rain_mm_h, live_times=live_times)
        usual_desc = (
            self._describe(usual, zones, street, hour=h, rain_mm_h=rain_mm_h, slow=slow, blocked=red_blocked,
                           live_times=live_times)
            if usual else None
        )
        u_km = usual_desc["km"] if usual_desc else None
        u_min = usual_desc["min_free"] if usual_desc else None  # caps compare free-flow with free-flow

        # Several practical routes avoiding every flagged waterlogging zone.
        paths = self.alternatives(
            s, t, blocked, slow, usual_km=u_km, usual_min=u_min, max_options=max_options,
            hour=h, rain_mm_h=rain_mm_h, live_times=live_times,
        )
        extended_detour = False
        if not paths:
            paths = self.alternatives(
                s, t, blocked, slow, usual_km=u_km, usual_min=u_min,
                enforce_usual_cap=False, max_options=max_options,
                hour=h, rain_mm_h=rain_mm_h, live_times=live_times,
            )
            extended_detour = bool(paths)
        ctx = (blocked, slow, frozenset())
        options = [
            self._describe(p, zones, street, ctx, hour=h, rain_mm_h=rain_mm_h, slow=slow, blocked=red_blocked,
                           live_times=live_times)
            | {"fallback": False, "extended_detour": extended_detour}
            for p in paths
        ]
        unsafe_options = []
        if not options:
            unsafe_ctx = (frozenset(), slow, red_blocked)
            unsafe_paths = self.alternatives(
                s,
                t,
                frozenset(),
                slow,
                red_blocked,
                usual_km=u_km,
                usual_min=u_min,
                enforce_usual_cap=False,
                max_options=max_options,
                hour=h,
                rain_mm_h=rain_mm_h,
                live_times=live_times,
            )
            for path in unsafe_paths:
                description = self._describe(
                    path,
                    zones,
                    street,
                    unsafe_ctx,
                    hour=h,
                    rain_mm_h=rain_mm_h,
                    slow=slow,
                    blocked=red_blocked,
                    live_times=live_times,
                )
                crosses_risk = any(
                    "(red)" in crossing.lower() or "(amber)" in crossing.lower()
                    for crossing in description["crosses"]
                )
                uses_risk_edge = any(edge in unsafe for edge in description["edges"])
                if crosses_risk or uses_risk_edge:
                    unsafe_options.append(description | {"unsafe": True})
            if not unsafe_options and usual_desc:
                crosses_risk = any(
                    "(red)" in crossing.lower() or "(amber)" in crossing.lower()
                    for crossing in usual_desc["crosses"]
                )
                uses_risk_edge = any(edge in unsafe for edge in usual_desc["edges"])
                if crosses_risk or uses_risk_edge:
                    unsafe_options.append(usual_desc | {"unsafe": True})
        return {
            "zones": zones,
            "usual": usual_desc,
            "safe": options[0] if options else None,
            "options": options,
            "unsafe_options": unsafe_options,
            "blocked_segments": len(blocked),
            "slow_edges": slow,
            "blocked_edges": blocked,
            "eta_hour": h,
            "rain_mm_h": rain_mm_h,
            "inside_red_zone": {"start": self._red_zone_at(origin, zones), "end": self._red_zone_at(dest, zones)},
            "inside_risk_zone": {
                "start": self._risk_zone_at(origin, zones),
                "end": self._risk_zone_at(dest, zones),
            },
        }

    def _free_or_live(self, e, live_times):
        """Seconds used by the detour caps: the live time when reported, else OSM free-flow."""
        if live_times and live_times.get(e):
            return float(live_times[e])
        return float(self.g.edges[e]["travel_time"])

    def _edges_to_latlon(self, edges):
        coords = []
        for (u, v, k) in edges:
            d = self.g[u][v][k]
            seg = list(d["geometry"].coords) if "geometry" in d else [
                (self.g.nodes[u]["x"], self.g.nodes[u]["y"]),
                (self.g.nodes[v]["x"], self.g.nodes[v]["y"]),
            ]
            coords.extend(seg if not coords else seg[1:])
        return [[round(lat, 5), round(lon, 5)] for lon, lat in coords]

    def route_profile(
        self, edges, hour=None, rain_mm_h=0.0, slow=frozenset(), heavy=frozenset(), live_times=None
    ):
        """How fast each segment of a route should be driven, from the road's own data.

        For every segment this returns its length, the typical-traffic seconds that
        pipeline/travel_time.py gives that road class at this hour (road-class speed cap, hourly
        congestion, junction delay, rain, flood and live penalties all included) and the resulting
        m/s, with a cumulative km_at_end. A simulated drive can then follow the road it is on
        instead of one constant speed, so a highway reads as a highway and a minor road as a minor
        road.
        """
        h = travel_time.now_hour() if hour is None else hour
        out, km = [], 0.0
        for e in edges:
            e = tuple(e)
            if e not in self.g.edges:
                continue
            d = self.g.edges[e]
            length_m = max(1.0, float(d.get("length", 1.0)))
            seconds = max(1.0, travel_time.edge_seconds(
                d,
                h,
                rain_mm_h=rain_mm_h,
                is_slow=(e in slow),
                is_heavy=(e in heavy),
                live_s=(live_times.get(e) if live_times else None),
            ))
            km += length_m / 1000.0
            out.append({
                "edge": [int(e[0]), int(e[1]), int(e[2])],
                "length_m": round(length_m, 1),
                "seconds": round(seconds, 1),
                "mps": round(length_m / seconds, 2),
                "km_at_end": round(km, 4),
            })
        return out

    def navigation_step(
        self,
        pos,
        dest,
        active_edges,
        assessed,
        street=None,
        hour=None,
        rain_mm_h=0.0,
        live_times=None,
        last_reroute_ts=0.0,
        now_ts=None,
    ):
        """Rolling-horizon dynamic rerouter for every step of an active GO journey.

        1. Snaps `pos` to `active_edges` (detecting off-route > 65m).
        2. Re-evaluates remaining ETA & live congestion/flooding along the current route.
        3. Searches up to 2 branch-ahead alternative routes from the next junction >= 150m ahead.
        4. Applies anti-flapping hysteresis (>= 3 min & >= 12% savings + 90s cooldown, or flood ahead)
           to decide whether to surface a Switch / Keep recommendation.
        """
        import time as _time
        now = float(now_ts if now_ts is not None else _time.time())
        h = travel_time.now_hour() if hour is None else hour
        zones = self.zones(assessed)
        blocked, slow = self._affected(zones)
        if street:
            blocked = blocked | street["blocked"]
            slow = (slow | street["slow"]) - blocked

        t_node = self.nearest_node(*dest)
        valid_edges = [tuple(e) for e in (active_edges or []) if tuple(e) in self.g.edges]
        # Speed to drive each segment at, so the simulated drive follows the road it is on. Profiled
        # over the whole route the client is driving, so the cumulative distances line up with the
        # polyline the client moves along.
        speed_profile = self.route_profile(
            [tuple(e) for e in (active_edges or [])],
            hour=h,
            rain_mm_h=rain_mm_h,
            slow=slow,
            heavy=blocked,
            live_times=live_times,
        )

        # Snap current GPS position to the active route's edges
        px, py = _to_utm(pos[1], pos[0])
        best_idx = 0
        best_dist_m = float("inf")
        for idx, e in enumerate(valid_edges):
            u, v, k = e
            d = self.g[u][v][k]
            if "geometry" in d:
                line = shp_transform(_to_utm, d["geometry"])
                dist = float(Point(px, py).distance(line))
            else:
                ux, uy = _to_utm(self.g.nodes[u]["x"], self.g.nodes[u]["y"])
                dist = float(np.hypot(px - ux, py - uy))
            if dist < best_dist_m:
                best_dist_m = dist
                best_idx = idx

        off_route = (not valid_edges) or (best_dist_m > 65.0)
        if off_route:
            fresh = self.route(pos, dest, assessed, street=street, hour=h, rain_mm_h=rain_mm_h, live_times=live_times)
            primary = fresh["safe"] or fresh["usual"]
            if primary is None:
                return {"status": "no_route", "on_route": False, "alternatives": [], "recommended_switch": None}
            alts = []
            for idx, opt in enumerate(fresh["options"][1:3], start=1):
                alts.append({
                    "id": f"alt-{idx}",
                    "label": f"Alt {idx}",
                    "edges": [[int(e[0]), int(e[1]), int(e[2])] for e in opt["edges"]],
                    "latlon": [[round(a, 5), round(b, 5)] for a, b in opt["latlon"]],
                    "branch_point": [round(pos[0], 5), round(pos[1], 5)],
                    "remaining_min": round(opt["min"], 1),
                    "delta_min": round(opt["min"] - primary["min"], 1),
                    "remaining_km": round(opt["km"], 2),
                    "reason": "Alternative from your current road",
                })
            return {
                "status": "rerouted_off_route",
                "on_route": False,
                "snap_m": round(best_dist_m, 1) if np.isfinite(best_dist_m) else None,
                "remaining_min": round(primary["min"], 1),
                "remaining_km": round(primary["km"], 2),
                "flood_ahead": False,
                "active_route": {
                    "edges": [[int(e[0]), int(e[1]), int(e[2])] for e in primary["edges"]],
                    "latlon": [[round(a, 5), round(b, 5)] for a, b in primary["latlon"]],
                },
                "speed_profile": self.route_profile(
                    [tuple(e) for e in primary["edges"]],
                    hour=h,
                    rain_mm_h=rain_mm_h,
                    slow=slow,
                    heavy=blocked,
                    live_times=live_times,
                ),
                "active_live_segments": [],
                "alternatives": alts,
                "recommended_switch": None,
            }

        rem_edges = valid_edges[best_idx:]
        rem_km = sum(self.g.edges[e]["length"] for e in rem_edges) / 1000.0
        _, rem_min, _, _ = travel_time.typical_minutes(
            self.g, rem_edges, h, rain_mm_h=rain_mm_h, slow=slow, heavy=blocked, live_times=live_times
        )
        # Estimate extra live jam delay ahead on the active route
        _, prior_min, _, _ = travel_time.typical_minutes(
            self.g, rem_edges, h, rain_mm_h=rain_mm_h, slow=slow, heavy=blocked, live_times=None
        )
        jam_ahead_min = max(0.0, rem_min - prior_min)
        flood_ahead = any(e in blocked for e in rem_edges[1:])

        # Collect live-congested segments along the remaining active route for color overlay
        active_live_segments = []
        if live_times:
            for e in rem_edges:
                if e not in live_times:
                    continue
                d = self.g.edges[e]
                t_free = max(1.0, float(d.get("travel_time", 10.0)))
                ratio = live_times[e] / t_free
                if ratio >= 1.3:
                    active_live_segments.append({
                        "latlon": self._edges_to_latlon([e]),
                        "ratio": round(ratio, 2),
                        "band": "standstill" if ratio >= 2.5 else "red" if ratio >= 1.8 else "amber",
                    })

        # Find lookahead branch junction (>= 150m ahead so we never propose impossible U-turns)
        acc_m = 0.0
        branch_offset = 0
        for idx, e in enumerate(rem_edges):
            acc_m += float(self.g.edges[e].get("length", 0.0))
            branch_offset = idx + 1
            if acc_m >= 150.0:
                break
        if branch_offset >= len(rem_edges):
            # Very close to destination — no mid-trip alternatives needed
            return {
                "status": "on_route",
                "on_route": True,
                "snap_m": round(best_dist_m, 1),
                "curr_edge_idx": best_idx,
                "remaining_min": round(rem_min, 1),
                "remaining_km": round(rem_km, 2),
                "jam_ahead_min": round(jam_ahead_min, 1),
                "flood_ahead": flood_ahead,
                "active_live_segments": active_live_segments,
                "speed_profile": speed_profile,
                "alternatives": [],
                "recommended_switch": None,
            }

        approach_edges = rem_edges[:branch_offset]
        branch_node = approach_edges[-1][1]
        branch_pt = [round(self.g.nodes[branch_node]["y"], 5), round(self.g.nodes[branch_node]["x"], 5)]

        # Protect start/end edges from hard block
        ends = set(self.g.out_edges(branch_node, keys=True)) | set(self.g.in_edges(t_node, keys=True))
        eff_slow = slow | (blocked & ends)
        eff_blocked = blocked - ends

        # Search up to 2 distinct branch-ahead alternatives using live_times + flood state
        cand_paths = self.alternatives(
            branch_node, t_node, eff_blocked, eff_slow,
            usual_km=max(0.5, rem_km), usual_min=max(2.0, rem_min),
            live_times=live_times, hour=h, rain_mm_h=rain_mm_h, max_options=3,
        )
        if not cand_paths and eff_blocked:
            cand_paths = self.alternatives(
                branch_node, t_node, frozenset(), eff_slow, heavy=eff_blocked,
                usual_km=max(0.5, rem_km), usual_min=max(2.0, rem_min),
                live_times=live_times, hour=h, rain_mm_h=rain_mm_h, max_options=2,
            )

        rem_set = set(rem_edges[branch_offset:])
        rem_tail_len = sum(self.g.edges[e]["length"] for e in rem_set) or 1.0
        alternatives = []
        for p in cand_paths:
            tail_edges = self._edges(p, eff_blocked, eff_slow, hour=h, rain_mm_h=rain_mm_h, live_times=live_times)
            if not tail_edges:
                continue
            overlap = sum(self.g.edges[e]["length"] for e in tail_edges if e in rem_set) / rem_tail_len
            if overlap > 0.80:
                continue  # essentially the same path as the active route
            full_alt_edges = approach_edges + tail_edges
            alt_km = sum(self.g.edges[e]["length"] for e in full_alt_edges) / 1000.0
            _, alt_min, _, _ = travel_time.typical_minutes(
                self.g, full_alt_edges, h, rain_mm_h=rain_mm_h, slow=eff_slow, heavy=eff_blocked, live_times=live_times
            )
            delta_min = alt_min - rem_min
            alt_flood = any(e in blocked for e in tail_edges)
            if flood_ahead and not alt_flood:
                reason = "Avoids flooded road ahead"
            elif delta_min <= -2.0 and jam_ahead_min >= 2.0:
                reason = f"Avoids live jam ahead (saves {round(abs(delta_min))} min)"
            elif delta_min <= -1.0:
                reason = f"Faster by {round(abs(delta_min))} min"
            else:
                reason = f"{'+' if delta_min >= 0 else ''}{round(delta_min)} min alternative"

            alternatives.append({
                "id": f"dyn-{len(alternatives) + 1}",
                "label": f"Alt {len(alternatives) + 1}",
                "edges": [[int(e[0]), int(e[1]), int(e[2])] for e in full_alt_edges],
                "latlon": self._edges_to_latlon(full_alt_edges),
                "branch_point": branch_pt,
                "remaining_min": round(alt_min, 1),
                "delta_min": round(delta_min, 1),
                "remaining_km": round(alt_km, 2),
                "avoids_flood": bool(flood_ahead and not alt_flood),
                "reason": reason,
            })
            if len(alternatives) >= 2:
                break

        # Sort alternatives fastest first
        alternatives.sort(key=lambda a: a["delta_min"])

        # Anti-flapping hysteresis check for Switch / Keep banner
        recommended_switch = None
        cooldown_ok = (now - float(last_reroute_ts or 0.0)) >= 90.0
        if alternatives:
            best_alt = alternatives[0]
            min_save = max(2.5, 0.12 * rem_min)
            if best_alt["avoids_flood"] or (cooldown_ok and best_alt["delta_min"] <= -min_save):
                recommended_switch = best_alt

        return {
            "status": "reroute_suggested" if recommended_switch else "on_route",
            "on_route": True,
            "snap_m": round(best_dist_m, 1),
            "curr_edge_idx": best_idx,
            "remaining_min": round(rem_min, 1),
            "remaining_km": round(rem_km, 2),
            "jam_ahead_min": round(jam_ahead_min, 1),
            "flood_ahead": flood_ahead,
            "active_live_segments": active_live_segments,
            "speed_profile": speed_profile,
            "alternatives": alternatives,
            "recommended_switch": recommended_switch,
        }

    @staticmethod
    def _red_zone_at(latlon, zones):
        """Name of the red hotspot zone the place lies in, if any: then no route can avoid it."""
        if zones is None:
            return None
        pt = Point(*_to_utm(latlon[1], latlon[0]))
        hit = [z.name for z in zones.itertuples() if z.status == "red" and z.geometry.contains(pt)]
        return hit[0] if hit else None

    @staticmethod
    def _risk_zone_at(latlon, zones):
        """Name and status of any hotspot waterlogging zone containing a trip endpoint."""
        if zones is None:
            return None
        pt = Point(*_to_utm(latlon[1], latlon[0]))
        hit = [z for z in zones.itertuples() if z.status in ("red", "amber") and z.geometry.contains(pt)]
        return f"{hit[0].name} ({hit[0].status})" if hit else None
