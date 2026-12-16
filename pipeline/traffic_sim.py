"""Optional Bengaluru live-traffic fleet simulator (OFF by default).

Feeds realistic virtual vehicles into `LiveTrafficEngine.ingest_ping(..., source="sim")`
so live traffic overlays and mid-journey dynamic rerouting can be demonstrated and stress-tested
even when only 1-2 physical phones are connected.
"""
import math
import random
import threading
import time
from typing import Dict, List, Optional, Tuple

import networkx as nx

from pipeline import routing

# Well-known Bengaluru congestion corridors (lat, lon) for one-click jam injection demos
JAM_PRESETS = {
    "silk_board": {
        "label": "Silk Board Junction Jam",
        "origin": (12.9255, 77.6195),
        "dest": (12.9125, 77.6380),
        "speed_kmh": 5.5,
    },
    "bellandur_orr": {
        "label": "ORR Bellandur Standstill",
        "origin": (12.9210, 77.6640),
        "dest": (12.9420, 77.6930),
        "speed_kmh": 5.0,
    },
    "hebbal": {
        "label": "Hebbal Flyover Bottleneck",
        "origin": (13.0250, 77.5900),
        "dest": (13.0500, 77.5930),
        "speed_kmh": 6.0,
    },
    "marathahalli": {
        "label": "Marathahalli Bridge Jam",
        "origin": (12.9520, 77.6980),
        "dest": (12.9680, 77.7050),
        "speed_kmh": 5.5,
    },
}


class TrafficSimulator:
    """Off-by-default background fleet simulator feeding LiveTrafficEngine."""

    def __init__(self, router: routing.Router, live_traffic):
        self.router = router
        self.live_traffic = live_traffic
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._vehicles: List[dict] = []
        self._active_jams: Dict[str, dict] = {}
        self._n_vehicles = 0

    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _spawn_vehicle(self, idx: int) -> Optional[dict]:
        places = list(routing.PLACES.values())
        o_pt, d_pt = random.sample(places, 2)
        u = self.router.nearest_node(*o_pt)
        v = self.router.nearest_node(*d_pt)
        if u == v:
            return None
        try:
            nodes = nx.shortest_path(self.router.g, u, v, weight="travel_time")
        except nx.NetworkXNoPath:
            return None
        edges = []
        for a, b in zip(nodes[:-1], nodes[1:]):
            k = min(self.router.g[a][b], key=lambda kk: self.router.g[a][b][kk].get("travel_time", 1e9))
            edges.append((a, b, k))
        if not edges:
            return None
        return {
            "sid": f"sim-fleet-{idx}",
            "edges": edges,
            "edge_idx": random.randint(0, max(0, len(edges) - 1)),
            "progress_m": 0.0,
            "speed_factor": random.uniform(0.75, 1.15),
        }

    def start(self, n_vehicles: int = 80) -> dict:
        with self._lock:
            if self.is_running():
                return self.status()
            self._stop_evt.clear()
            self._n_vehicles = max(10, min(250, int(n_vehicles)))
            self._vehicles = []
            for i in range(self._n_vehicles):
                v = self._spawn_vehicle(i)
                if v is not None:
                    self._vehicles.append(v)
            self._thread = threading.Thread(target=self._run_loop, name="traffic-sim", daemon=True)
            self._thread.start()
            return self.status()

    def stop(self) -> dict:
        with self._lock:
            self._stop_evt.set()
            t = self._thread
            self._thread = None
            self._vehicles = []
            self._active_jams.clear()
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self.live_traffic.clear_simulated()
        return self.status()

    def inject_preset_jam(self, preset_key: str) -> dict:
        if preset_key not in JAM_PRESETS:
            raise ValueError(f"Unknown jam preset: {preset_key}")
        p = JAM_PRESETS[preset_key]
        u = self.router.nearest_node(*p["origin"])
        v = self.router.nearest_node(*p["dest"])
        nodes = nx.shortest_path(self.router.g, u, v, weight="travel_time")
        edges = []
        for a, b in zip(nodes[:-1], nodes[1:]):
            k = min(self.router.g[a][b], key=lambda kk: self.router.g[a][b][kk].get("travel_time", 1e9))
            edges.append((a, b, k))
        n = self.live_traffic.inject_jam(edges, speed_kmh=p["speed_kmh"], n_vehicles=10, tag=preset_key)
        with self._lock:
            self._active_jams[preset_key] = {
                "key": preset_key,
                "label": p["label"],
                "edges": len(edges),
                "speed_kmh": p["speed_kmh"],
                "injected_at": round(time.time(), 1),
            }
        return {"ok": True, "injected_edges": n, "jam": self._active_jams[preset_key]}

    def inject_route_jam(self, edges: List[Tuple[int, int, int]], speed_kmh: float = 5.0, label: str = "Live Jam Ahead") -> dict:
        """Inject a realistic jam on a slice of edges ahead of an active navigator."""
        valid = [tuple(e) for e in edges if tuple(e) in self.router.g.edges]
        if not valid:
            return {"ok": False, "injected_edges": 0}
        n = self.live_traffic.inject_jam(valid, speed_kmh=speed_kmh, n_vehicles=12, tag="ahead")
        with self._lock:
            self._active_jams["ahead"] = {
                "key": "ahead",
                "label": label,
                "edges": n,
                "speed_kmh": speed_kmh,
                "injected_at": round(time.time(), 1),
            }
        return {"ok": True, "injected_edges": n, "jam": self._active_jams["ahead"]}

    def clear_jams(self) -> dict:
        with self._lock:
            self._active_jams.clear()
        self.live_traffic.clear_simulated()
        return self.status()

    def status(self) -> dict:
        return {
            "running": self.is_running(),
            "n_vehicles": len(self._vehicles) if self.is_running() else 0,
            "active_jams": list(self._active_jams.values()),
            "presets": {k: v["label"] for k, v in JAM_PRESETS.items()},
        }

    def _run_loop(self):
        dt = 2.0
        while not self._stop_evt.is_set():
            live_times = self.live_traffic.live_edge_times()
            now = time.time()
            for idx, veh in enumerate(self._vehicles):
                if self._stop_evt.is_set():
                    break
                e = veh["edges"][veh["edge_idx"]]
                d = self.router.g.edges[e]
                length_m = max(10.0, float(d.get("length", 50.0)))
                # Obey live congestion on this edge if present, else realistic urban speed
                t_edge = live_times.get(e, max(length_m / 8.5, float(d.get("travel_time", length_m / 9.0)) * 1.45))
                speed_mps = max(1.5, min(16.0, (length_m / max(t_edge, 1.0)) * veh["speed_factor"]))

                veh["progress_m"] += speed_mps * dt
                while veh["progress_m"] >= length_m:
                    veh["progress_m"] -= length_m
                    veh["edge_idx"] += 1
                    if veh["edge_idx"] >= len(veh["edges"]):
                        respawn = self._spawn_vehicle(idx)
                        if respawn is not None:
                            self._vehicles[idx] = respawn
                            veh = respawn
                        else:
                            veh["edge_idx"] = 0
                        break
                    e = veh["edges"][veh["edge_idx"]]
                    length_m = max(10.0, float(self.router.g.edges[e].get("length", 50.0)))

                u, v, _ = veh["edges"][veh["edge_idx"]]
                frac = max(0.0, min(1.0, veh["progress_m"] / max(length_m, 1.0)))
                lat1, lon1 = self.router.g.nodes[u]["y"], self.router.g.nodes[u]["x"]
                lat2, lon2 = self.router.g.nodes[v]["y"], self.router.g.nodes[v]["x"]
                lat = lat1 + (lat2 - lat1) * frac
                lon = lon1 + (lon2 - lon1) * frac
                brg = (math.degrees(math.atan2(lon2 - lon1, lat2 - lat1)) + 360.0) % 360.0
                self.live_traffic.ingest_ping(
                    session_id=veh["sid"],
                    lat=lat,
                    lon=lon,
                    speed_mps=speed_mps,
                    heading_deg=brg,
                    accuracy_m=6.0,
                    ts=now,
                    source="sim",
                )
            self._stop_evt.wait(dt)
