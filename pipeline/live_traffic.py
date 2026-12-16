"""Crowdsourced GPS Live Traffic Engine (in-memory, heading-aware map matching + Bayesian fusion).

Ingests anonymous GPS probes from active navigators (real phones or optional demo simulator):
  1. Snaps each GPS ping to the best directed OSM edge (u, v, k) using a UTM cKDTree +
     heading alignment filter + topological continuity bonus (prevents cross-carriageway leaks).
  2. Aggregates per-edge unique vehicles (`session_id`) and recency-weighted median speed over
     a rolling 10-minute window (so 1 parked car never counts as 40 vehicles).
  3. Blends observed speed with our calibrated time-of-day prior (`pipeline.travel_time`) via
     confidence weight w = min(1.0, unique_vehicles / N_FULL_CONFIDENCE).
  4. Propagates a decaying 1-hop upstream queue spillover behind severe jams (ratio > 2.0).
"""
from collections import defaultdict, deque
import math
import threading
import time
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

import config
from pipeline import travel_time

WINDOW_S = 600.0            # 10-minute rolling observation window
HALF_LIFE_S = 180.0         # 3-minute recency half-life for speed weighting
N_FULL_CONFIDENCE = 5.0     # >= 5 distinct vehicles -> 100% live speed confidence
MAX_ACCURACY_M = 40.0       # drop noisy GPS pings (> 40m accuracy)
MAX_SPEED_MPS = 36.0        # > 130 km/h inside city -> GPS glitch
MIN_SPEED_MPS = 1.2         # ~4.3 km/h crawl floor to avoid division-by-zero blowups
MATCH_RADIUS_M = 48.0       # primary snap radius in UTM meters
FALLBACK_RADIUS_M = 80.0
HEADING_MIN_SPEED_MPS = 1.8 # only enforce heading filter when moving (> 6.5 km/h)
HEADING_COS_MIN = 0.45      # ~63 deg max deviation from road direction
SPILLOVER_RATIO = 2.0       # upstream propagation threshold
SPILLOVER_DECAY = 0.45      # fraction of excess delay propagated 1 hop upstream
SNAPSHOT_CACHE_S = 2.0      # cache computed edge_times snapshot for 2 seconds
MAX_SESSIONS = 10_000       # hard cap on tracked sessions to bound memory in long-running prod
MAX_PROBES_PER_EDGE = 200   # hard cap on probes retained per edge

_to_utm = Transformer.from_crs("EPSG:4326", config.CRS_METRIC, always_xy=True).transform


def _bearing_deg(x1: float, y1: float, x2: float, y2: float) -> float:
    """Compass bearing in degrees [0, 360) from UTM (x1, y1) to (x2, y2)."""
    dx, dy = x2 - x1, y2 - y1
    if dx == 0.0 and dy == 0.0:
        return 0.0
    return (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0


def _angle_cos(a_deg: float, b_deg: float) -> float:
    return math.cos(math.radians(a_deg - b_deg))


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


class LiveTrafficEngine:
    """Thread-safe in-memory crowdsourced GPS traffic aggregator over an OSMnx MultiDiGraph."""

    def __init__(self, g):
        self.g = g
        self._lock = threading.RLock()
        self._edge_probes: Dict[Tuple, deque] = defaultdict(deque)
        self._sessions: Dict[str, dict] = {}
        self._cache_at: float = 0.0
        self._cache_hour: int = -1
        self._cache_rain: float = -1.0
        self._cache_times: Dict[Tuple, float] = {}
        self._cache_meta: Dict[Tuple, dict] = {}
        self._build_spatial_index()

    def _build_spatial_index(self):
        pts_xy: List[Tuple[float, float]] = []
        sample_edges: List[Tuple] = []
        sample_bearings: List[float] = []
        self._edge_length: Dict[Tuple, float] = {}
        self._edge_latlon: Dict[Tuple, List[List[float]]] = {}

        for u, v, k, d in self.g.edges(keys=True, data=True):
            e = (u, v, k)
            length_m = max(1.0, float(d.get("length", 50.0)))
            self._edge_length[e] = length_m
            geom = d.get("geometry")
            if geom is not None:
                coords = list(geom.coords)
            else:
                coords = [
                    (self.g.nodes[u]["x"], self.g.nodes[u]["y"]),
                    (self.g.nodes[v]["x"], self.g.nodes[v]["y"]),
                ]
            self._edge_latlon[e] = [[round(lat, 5), round(lon, 5)] for lon, lat in coords]

            # Convert polyline vertices to UTM and sample midpoints every ~60m for accurate snapping
            utm_pts = [_to_utm(lon, lat) for lon, lat in coords]
            for i in range(len(utm_pts) - 1):
                x1, y1 = utm_pts[i]
                x2, y2 = utm_pts[i + 1]
                seg_len = math.hypot(x2 - x1, y2 - y1)
                if seg_len < 1e-3:
                    continue
                brg = _bearing_deg(x1, y1, x2, y2)
                n_sub = max(1, int(seg_len // 60.0) + 1)
                for s in range(n_sub):
                    frac = (s + 0.5) / n_sub
                    pts_xy.append((x1 + (x2 - x1) * frac, y1 + (y2 - y1) * frac))
                    sample_edges.append(e)
                    sample_bearings.append(brg)

        self._tree = cKDTree(np.array(pts_xy, dtype=np.float64))
        self._sample_edges = sample_edges
        self._sample_bearings = np.array(sample_bearings, dtype=np.float64)

    def match_gps(
        self,
        lat: float,
        lon: float,
        heading_deg: Optional[float] = None,
        speed_mps: Optional[float] = None,
        accuracy_m: Optional[float] = None,
        prev_edge: Optional[Tuple] = None,
    ) -> Tuple[Optional[Tuple], float]:
        """Map-match a GPS point to the best directed edge (u, v, k) and distance in meters."""
        if accuracy_m is not None and accuracy_m > MAX_ACCURACY_M:
            return None, float("inf")
        if speed_mps is not None and speed_mps > MAX_SPEED_MPS:
            return None, float("inf")

        x, y = _to_utm(lon, lat)
        idxs = self._tree.query_ball_point([x, y], r=MATCH_RADIUS_M)
        if not idxs:
            idxs = self._tree.query_ball_point([x, y], r=FALLBACK_RADIUS_M)
        if not idxs:
            return None, float("inf")

        enforce_heading = (
            heading_deg is not None
            and (speed_mps is None or speed_mps >= HEADING_MIN_SPEED_MPS)
        )

        best_edge = None
        best_score = float("inf")
        best_dist = float("inf")

        for idx in idxs:
            e = self._sample_edges[idx]
            px, py = self._tree.data[idx]
            dist = math.hypot(x - px, y - py)

            if enforce_heading:
                cos_diff = _angle_cos(heading_deg, float(self._sample_bearings[idx]))
                if cos_diff < HEADING_COS_MIN:
                    continue
                heading_pen = (1.0 - cos_diff) * 20.0
            else:
                heading_pen = 0.0

            continuity_bonus = 0.0
            if prev_edge is not None:
                if e == prev_edge:
                    continuity_bonus = -16.0
                elif e[0] == prev_edge[1]:
                    continuity_bonus = -12.0

            score = dist + heading_pen + continuity_bonus
            if score < best_score:
                best_score = score
                best_edge = e
                best_dist = dist

        return best_edge, best_dist

    def ingest_ping(
        self,
        session_id: str,
        lat: float,
        lon: float,
        speed_mps: Optional[float] = None,
        heading_deg: Optional[float] = None,
        accuracy_m: Optional[float] = None,
        ts: Optional[float] = None,
        source: str = "real",
    ) -> dict:
        """Ingest one GPS probe ping and update live edge telemetry."""
        now = float(ts if ts is not None else time.time())
        with self._lock:
            prev = self._sessions.get(session_id)
            prev_edge = prev["edge"] if prev and (now - prev["ts"] < 120.0) else None

            # Estimate speed/heading from previous ping if device didn't supply them
            est_speed = speed_mps
            est_heading = heading_deg
            if prev is not None and 0.5 <= (now - prev["ts"]) <= 30.0:
                dt = now - prev["ts"]
                dist_m = _haversine_m(prev["lat"], prev["lon"], lat, lon)
                if est_speed is None:
                    est_speed = dist_m / dt
                if est_heading is None and dist_m >= 5.0:
                    x1, y1 = _to_utm(prev["lon"], prev["lat"])
                    x2, y2 = _to_utm(lon, lat)
                    est_heading = _bearing_deg(x1, y1, x2, y2)

            edge, snap_m = self.match_gps(
                lat,
                lon,
                heading_deg=est_heading,
                speed_mps=est_speed,
                accuracy_m=accuracy_m,
                prev_edge=prev_edge,
            )

            self._sessions[session_id] = {
                "lat": lat,
                "lon": lon,
                "ts": now,
                "edge": edge,
                "source": source,
            }

            if edge is None or est_speed is None or est_speed < 0.0 or est_speed > MAX_SPEED_MPS:
                return {"matched": False, "edge": None, "snap_m": round(snap_m, 1) if math.isfinite(snap_m) else None}

            # Clamp tiny stationary jitter to crawl floor so stopped traffic in a queue still registers
            clamped_speed = max(MIN_SPEED_MPS, float(est_speed))
            q = self._edge_probes[edge]
            q.append((now, session_id, clamped_speed, source))
            while len(q) > MAX_PROBES_PER_EDGE:
                q.popleft()
            if len(self._sessions) > MAX_SESSIONS:
                # Evict oldest 10% of sessions to keep memory strictly bounded
                oldest = sorted(self._sessions.items(), key=lambda kv: kv[1]["ts"])[: MAX_SESSIONS // 10]
                for old_sid, _ in oldest:
                    del self._sessions[old_sid]
            self._cache_at = 0.0  # invalidate snapshot cache
            return {
                "matched": True,
                "edge": [int(edge[0]), int(edge[1]), int(edge[2])],
                "snap_m": round(snap_m, 1),
                "speed_kmh": round(clamped_speed * 3.6, 1),
            }

    def inject_jam(
        self,
        edges: Iterable[Tuple],
        speed_kmh: float = 6.0,
        n_vehicles: int = 10,
        tag: str = "jam",
    ) -> int:
        """Inject synthetic slow-moving vehicles onto specific directed edges (for demos/testing)."""
        now = time.time()
        speed_mps = max(MIN_SPEED_MPS, float(speed_kmh) / 3.6)
        count = 0
        with self._lock:
            for e in edges:
                if e not in self._edge_length:
                    continue
                q = self._edge_probes[e]
                for i in range(max(1, int(n_vehicles))):
                    sid = f"sim-{tag}-{i}"
                    q.append((now, sid, speed_mps, "sim"))
                count += 1
            self._cache_at = 0.0
        return count

    def clear_simulated(self) -> int:
        """Remove all simulated ('sim') probes while preserving real GPS telemetry."""
        removed = 0
        with self._lock:
            for e in list(self._edge_probes.keys()):
                q = self._edge_probes[e]
                kept = deque(p for p in q if p[3] != "sim")
                removed += len(q) - len(kept)
                if kept:
                    self._edge_probes[e] = kept
                else:
                    del self._edge_probes[e]
            for sid in [s for s, v in self._sessions.items() if v.get("source") == "sim"]:
                del self._sessions[sid]
            self._cache_at = 0.0
        return removed

    def _prune_locked(self, now: float):
        cutoff = now - WINDOW_S
        for e in list(self._edge_probes.keys()):
            q = self._edge_probes[e]
            while q and q[0][0] < cutoff:
                q.popleft()
            if not q:
                del self._edge_probes[e]
        for sid in [s for s, v in self._sessions.items() if v["ts"] < cutoff]:
            del self._sessions[sid]

    def _compute_snapshot_locked(self, hour: int, rain_mm_h: float):
        now = time.time()
        if (
            self._cache_at > 0.0
            and (now - self._cache_at) < SNAPSHOT_CACHE_S
            and self._cache_hour == hour
            and abs(self._cache_rain - rain_mm_h) < 0.1
        ):
            return self._cache_times, self._cache_meta

        self._prune_locked(now)
        times: Dict[Tuple, float] = {}
        meta: Dict[Tuple, dict] = {}
        severe_edges: List[Tuple[Tuple, float]] = []

        for e, q in self._edge_probes.items():
            # Group pings by session_id so 1 vehicle sending 30 pings counts as 1 vehicle
            per_veh: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
            sources = set()
            for ts, sid, spd, src in q:
                per_veh[sid].append((ts, spd))
                sources.add(src)

            n_veh = len(per_veh)
            if n_veh == 0:
                continue

            # Recency-weighted average of each vehicle's median speed
            w_sum = 0.0
            v_sum = 0.0
            for samples in per_veh.values():
                latest_ts = max(t for t, _ in samples)
                med_spd = float(np.median([s for _, s in samples]))
                age = max(0.0, now - latest_ts)
                recency_w = 0.5 ** (age / HALF_LIFE_S)
                w_sum += recency_w
                v_sum += recency_w * med_spd

            v_obs = max(MIN_SPEED_MPS, v_sum / max(w_sum, 1e-6))
            d = self.g.edges[e]
            length_m = self._edge_length[e]
            t_prior = travel_time.edge_seconds(d, hour, rain_mm_h=rain_mm_h)
            t_free = max(1.0, float(d.get("travel_time", length_m / 10.0)))
            t_obs = length_m / v_obs

            conf = min(1.0, n_veh / N_FULL_CONFIDENCE)
            t_live = (1.0 - conf) * t_prior + conf * t_obs
            ratio = t_live / max(t_free, 1.0)

            times[e] = t_live
            meta[e] = {
                "n_veh": n_veh,
                "speed_kmh": round((length_m / max(t_live, 0.5)) * 3.6, 1),
                "ratio": round(ratio, 2),
                "conf": round(conf, 2),
                "band": (
                    "standstill" if ratio >= 2.5
                    else "red" if ratio >= 1.8
                    else "amber" if ratio >= 1.3
                    else "green"
                ),
                "source": "real" if "real" in sources else "sim",
            }
            if ratio >= SPILLOVER_RATIO:
                severe_edges.append((e, max(0.0, t_live - t_prior)))

        # 1-hop upstream queue spillover behind severe jams
        for e, excess_s in severe_edges:
            u, v = e[0], e[1]
            for pred in self.g.predecessors(u):
                if pred == v:
                    # The opposite carriageway (v -> u) enters u too, but its traffic is not queuing for
                    # u -> v: spilling the jam onto it slowed oncoming traffic on two-way roads.
                    continue
                for k_in, d_in in self.g[pred][u].items():
                    e_in = (pred, u, k_in)
                    if e_in in meta and meta[e_in]["conf"] >= 0.4:
                        continue
                    t_base = times.get(e_in, travel_time.edge_seconds(d_in, hour, rain_mm_h=rain_mm_h))
                    t_spill = t_base + excess_s * SPILLOVER_DECAY
                    t_free_in = max(1.0, float(d_in.get("travel_time", 10.0)))
                    ratio_in = t_spill / t_free_in
                    times[e_in] = t_spill
                    meta[e_in] = {
                        "n_veh": meta[e_in]["n_veh"] if e_in in meta else 0,
                        "speed_kmh": round((self._edge_length[e_in] / max(t_spill, 0.5)) * 3.6, 1),
                        "ratio": round(ratio_in, 2),
                        "conf": 0.35,
                        "band": "red" if ratio_in >= 1.8 else "amber" if ratio_in >= 1.3 else "green",
                        "source": "spillover",
                    }

        self._cache_at = now
        self._cache_hour = hour
        self._cache_rain = rain_mm_h
        self._cache_times = times
        self._cache_meta = meta
        return times, meta

    def live_edge_times(self, hour: Optional[int] = None, rain_mm_h: float = 0.0) -> Dict[Tuple, float]:
        """Return {edge: fused_live_seconds} for all edges with recent probes or spillover."""
        h = travel_time.now_hour() if hour is None else int(hour)
        with self._lock:
            times, _ = self._compute_snapshot_locked(h, rain_mm_h)
            return dict(times)

    def snapshot_for_map(self, hour: Optional[int] = None, rain_mm_h: float = 0.0, limit: int = 350) -> dict:
        """Compact live traffic payload for map rendering (congested edges + summary metrics)."""
        h = travel_time.now_hour() if hour is None else int(hour)
        with self._lock:
            _, meta = self._compute_snapshot_locked(h, rain_mm_h)
            segments = []
            for e, m in meta.items():
                if m["ratio"] < 1.25:
                    continue
                segments.append({
                    "edge": [int(e[0]), int(e[1]), int(e[2])],
                    "latlon": self._edge_latlon[e],
                    "ratio": m["ratio"],
                    "band": m["band"],
                    "speed_kmh": m["speed_kmh"],
                    "n_veh": m["n_veh"],
                    "source": m["source"],
                })
            # Sort worst congestion first and cap payload size
            segments.sort(key=lambda s: -s["ratio"])
            segments = segments[:limit]

            real_s = sum(1 for v in self._sessions.values() if v.get("source") == "real")
            sim_s = sum(1 for v in self._sessions.values() if v.get("source") == "sim")
            return {
                "updated_at": round(time.time(), 1),
                "active_vehicles": real_s + sim_s,
                "real_vehicles": real_s,
                "sim_vehicles": sim_s,
                "congested_edges": len(segments),
                "segments": segments,
            }
