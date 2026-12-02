"""Flood-aware routing on the OSM arterial road graph (OSMnx + NetworkX, offline, no API key).

Red hotspots become no-go zones: every road segment touching one is removed. Amber hotspots
become slow zones: travel time on those segments is multiplied by AMBER_PENALTY, so the route
avoids them when a reasonable detour exists. Zone radius defaults to RED_RADIUS_M / AMBER_RADIUS_M
and can be replaced per hotspot by the standing-water extent measured on the field visit.

On ML days (live forecast with the ML model, or a replay day), pipeline/street_risk.py adds the Stage 1
flood-prone streets: closed in High wards, slowed in Medium wards. A trip's first and last segments are
never closed (only slowed), and when no dry route exists the least risky one is returned, red segments
allowed but FALLBACK_RED_PENALTY times slower, flagged "fallback".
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

RED_RADIUS_M = 300
AMBER_RADIUS_M = 200
AMBER_PENALTY = 4.0
# Alternative routes for spreading traffic (Router.alternatives)
MAX_OPTIONS = 3
ALT_TRIES = 10
ALT_PENALTY = 1.5
MAX_OVERLAP = 0.6
MAX_SLOWDOWN = 1.6
FALLBACK_RED_PENALTY = 10.0  # no dry route: red segments this slow instead of closed (25 made 30 km detours for the same 1 red crossing)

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

    def _path(self, s, t, blocked=frozenset(), slow=frozenset(), heavy=frozenset(), extra=None):
        """Fastest path avoiding `blocked`; `slow`, `heavy` and the per-segment `extra` multipliers raise
        a segment's cost (used to steer alternative routes away from ones already found)."""
        def weight(u, v, data):
            best = None
            for k, d in data.items():
                if (u, v, k) in blocked:
                    continue
                e = (u, v, k)
                w = d["travel_time"] * (FALLBACK_RED_PENALTY if e in heavy else AMBER_PENALTY if e in slow else 1.0)
                if extra:
                    w *= extra.get(e, 1.0)
                best = w if best is None or w < best else best
            return best  # None hides the edge from Dijkstra

        try:
            return nx.shortest_path(self.g, s, t, weight=weight)
        except nx.NetworkXNoPath:
            return None

    def _describe(self, path, zones, street=None):
        coords, length, time = [], 0.0, 0.0
        street_hits = {}
        for u, v in zip(path[:-1], path[1:]):
            k = min(self.g[u][v], key=lambda k_: self.g[u][v][k_]["travel_time"])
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
        return {"latlon": [(lat, lon) for lon, lat in coords], "km": length / 1000,
                "min": time / 60, "crosses": crosses, "edges": self._edges(path)}

    def _edges(self, path):
        """The (u, v, key) segments a node path uses (the fastest of parallel segments)."""
        return [(u, v, min(self.g[u][v], key=lambda k: self.g[u][v][k]["travel_time"]))
                for u, v in zip(path[:-1], path[1:])]

    def alternatives(self, s, t, blocked, slow, heavy=frozenset()):
        """Up to MAX_OPTIONS safe routes that differ from each other, best first. After each route is
        found its segments cost ALT_PENALTY times more, pushing the next search onto other roads. A
        candidate is kept if it shares at most MAX_OVERLAP of its length with every kept route and is
        at most MAX_SLOWDOWN times slower than the best one (free-flow)."""
        kept, extra = [], {}
        for _ in range(ALT_TRIES):
            path = self._path(s, t, blocked, slow, heavy, extra)
            if path is None:
                break
            edges = self._edges(path)
            length = {e: self.g.edges[e]["length"] for e in edges}
            minutes = sum(self.g.edges[e]["travel_time"] for e in edges) / 60
            total = sum(length.values()) or 1.0
            if not kept or (minutes <= MAX_SLOWDOWN * kept[0][1] and all(
                    sum(l for e, l in length.items() if e in k_edges) / total <= MAX_OVERLAP for _, _, k_edges in kept)):
                kept.append((path, minutes, set(edges)))
                if len(kept) == MAX_OPTIONS:
                    break
            for e in edges:
                extra[e] = extra.get(e, 1.0) * ALT_PENALTY
        return [p for p, _, _ in kept]

    def route(self, origin, dest, assessed, street=None):
        """origin/dest: (lat, lon). Returns the usual fastest route and the flood-aware one.
        street: optional {"blocked", "slow", "edge_ward"} from pipeline.street_risk, added to the
        hotspot zones (ML mode: flood-prone streets in High wards blocked, in Medium wards slowed)."""
        s, t = self.nearest_node(*origin), self.nearest_node(*dest)
        zones = self.zones(assessed)
        usual = self._path(s, t)
        blocked, slow = self._affected(zones)
        if street:
            blocked = blocked | street["blocked"]
            slow = (slow | street["slow"]) - blocked
        # The trip has to leave its start and reach its end: those segments are slowed (and still flagged)
        # rather than blocked, so a flood-prone spot at the gate does not make the destination unreachable.
        ends = set(self.g.out_edges(s, keys=True)) | set(self.g.in_edges(t, keys=True))
        slow = slow | (blocked & ends)
        blocked = blocked - ends
        # Several different safe routes, so the traffic can be spread (pipeline/traffic.py).
        paths, fallback = self.alternatives(s, t, blocked, slow), False
        if not paths and blocked and usual:
            # No fully dry route: give the least risky ones, red streets allowed but very slow.
            paths, fallback = self.alternatives(s, t, frozenset(), slow, heavy=blocked), True
        options = [self._describe(p, zones, street) | {"fallback": fallback} for p in paths]
        return {
            "zones": zones,
            "usual": self._describe(usual, zones, street) if usual else None,
            "safe": options[0] if options else None,
            "options": options,
            "blocked_segments": len(blocked),
            "inside_red_zone": {"start": self._red_zone_at(origin, zones), "end": self._red_zone_at(dest, zones)},
        }

    @staticmethod
    def _red_zone_at(latlon, zones):
        """Name of the red hotspot zone the place lies in, if any: then no route can avoid it."""
        if zones is None:
            return None
        pt = Point(*_to_utm(latlon[1], latlon[0]))
        hit = [z.name for z in zones.itertuples() if z.status == "red" and z.geometry.contains(pt)]
        return hit[0] if hit else None
