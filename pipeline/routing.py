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

    def _edge_base_cost(self, d, hour=None, rain_mm_h=0.0):
        """Generalized time + fuel/distance cost in equivalent seconds."""
        h = travel_time.now_hour() if hour is None else hour
        seconds = travel_time.edge_seconds(d, h, rain_mm_h=rain_mm_h)
        return seconds + d["length"] * DIST_COST_S_PER_M

    def _best_key(
        self, u, v, blocked=frozenset(), slow=frozenset(), heavy=frozenset(), extra=None,
        hour=None, rain_mm_h=0.0,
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
            w = self._edge_base_cost(d, hour, rain_mm_h) * risk_mult
            if extra:
                w *= extra.get(e, 1.0)
            if best is None or w < best:
                best_k, best = k, w
        return best_k, best

    def _path(
        self, s, t, blocked=frozenset(), slow=frozenset(), heavy=frozenset(), extra=None,
        hour=None, rain_mm_h=0.0,
    ):
        """Lowest generalized-cost path (time + fuel/distance + flood risk) avoiding `blocked`."""
        def weight(u, v, data):
            return self._best_key(
                u, v, blocked, slow, heavy, extra, hour=hour, rain_mm_h=rain_mm_h
            )[1]  # None hides the edge from Dijkstra

        try:
            return nx.shortest_path(self.g, s, t, weight=weight)
        except nx.NetworkXNoPath:
            return None

    def _describe(self, path, zones, street=None, ctx=None, hour=None, rain_mm_h=0.0, slow=frozenset(), blocked=frozenset()):
        """ctx: (blocked, slow, heavy) the path was found with, so parallel segments resolve the same way.
        hour, rain_mm_h, slow, blocked: inputs for the typical-traffic time of the route."""
        coords, length, time = [], 0.0, 0.0
        street_hits = {}
        h = travel_time.now_hour() if hour is None else hour
        edges = self._edges(path, *(ctx or ()), hour=h, rain_mm_h=rain_mm_h)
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
            self.g, edges, h, rain_mm_h=rain_mm_h, slow=slow, heavy=blocked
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
        hour=None, rain_mm_h=0.0,
    ):
        """The (u, v, key) segments a node path uses (same choice between parallel segments as _path)."""
        out = []
        for u, v in zip(path[:-1], path[1:]):
            k, _ = self._best_key(
                u, v, blocked, slow, heavy, extra, hour=hour, rain_mm_h=rain_mm_h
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
        enforce_usual_cap=True, max_options=MAX_OPTIONS, hour=None, rain_mm_h=0.0,
    ):
        """Up to max_options practical safe routes that differ from each other, best first.
        Every kept route must satisfy BOTH distance and time detour caps relative to the usual
        route and relative to the best safe route, preventing city-circumference loops. When
        enforce_usual_cap is false, search for safe routes beyond the practical detour cap."""
        kept, extra = [], {}
        for _ in range(ALT_TRIES):
            path = self._path(s, t, blocked, slow, heavy, extra, hour, rain_mm_h)
            if path is None:
                break
            edges = self._edges(path, blocked, slow, heavy, extra, hour, rain_mm_h)
            length = {e: self.g.edges[e]["length"] for e in edges}
            km = sum(length.values()) / 1000.0
            minutes = sum(self.g.edges[e]["travel_time"] for e in edges) / 60.0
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

    def route(self, origin, dest, assessed, street=None, hour=None, rain_mm_h=0.0, max_options=MAX_OPTIONS):
        """origin/dest: (lat, lon). Returns the usual route and up to max_options dry alternatives.
        street: optional {"blocked", "slow", "edge_ward"} from pipeline.street_risk, added to the
        hotspot zones (ML mode: flood-prone streets in High wards blocked, in Medium wards slowed).
        If practical detour caps exclude all safe routes, retries without those caps."""
        s, t = self.nearest_node(*origin), self.nearest_node(*dest)
        zones = self.zones(assessed)
        red_blocked, amber_slow = self._affected(zones)
        if street:
            red_blocked = red_blocked | street["blocked"]
            amber_slow = (amber_slow | street["slow"]) - red_blocked
        # Both red and amber zones are excluded from every offered alternative.
        unsafe = red_blocked | amber_slow
        slow = amber_slow
        blocked = unsafe

        h = travel_time.now_hour() if hour is None else hour
        usual = self._path(s, t, hour=h, rain_mm_h=rain_mm_h)
        usual_desc = (
            self._describe(usual, zones, street, hour=h, rain_mm_h=rain_mm_h, slow=slow, blocked=red_blocked)
            if usual else None
        )
        u_km = usual_desc["km"] if usual_desc else None
        u_min = usual_desc["min_free"] if usual_desc else None  # caps compare free-flow with free-flow

        # Several practical routes avoiding every flagged waterlogging zone.
        paths = self.alternatives(
            s, t, blocked, slow, usual_km=u_km, usual_min=u_min, max_options=max_options,
            hour=h, rain_mm_h=rain_mm_h,
        )
        extended_detour = False
        if not paths:
            paths = self.alternatives(
                s, t, blocked, slow, usual_km=u_km, usual_min=u_min,
                enforce_usual_cap=False, max_options=max_options,
                hour=h, rain_mm_h=rain_mm_h,
            )
            extended_detour = bool(paths)
        ctx = (blocked, slow, frozenset())
        options = [
            self._describe(p, zones, street, ctx, hour=h, rain_mm_h=rain_mm_h, slow=slow, blocked=red_blocked)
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
