"""Flood-prone street spots for ML routing: Stage 1 GraphSAGE says WHERE, the Stage 2 ward model says WHEN.

Stage 1 (training/sage_improvements, out-of-fold by zone) scores ~157,000 road and drain points for how
flood-prone the spot is. The top TOP_SHARE of them city-wide are the "flood-prone spots" (2.7x more likely
than average to be within 150 m of an official BBMP/KSRSAC flood point). On a given day each spot takes its
ward's ML level: in a High ward the router treats it as a no-go zone, in a Medium ward as a slow zone.
This is the routing form of Varnika's street-level test (combined_models/node_level.py): ward risk x the
spot's Stage 1 score ranked streets better (AUC 0.703) than either stage alone (0.678 / 0.616).

Which road segments pass each spot is computed once, so a route request only takes set unions.
"""
import geopandas as gpd
import numpy as np
import pandas as pd

import config
from pipeline import labels

S1_CSV = config.ROOT / "training" / "sage_improvements" / "results" / "oof_node_predictions.csv"
TOP_SHARE = 0.02   # share of Stage 1 points treated as flood-prone spots (5% blocked 22% of trips on 19 May 2025)
RADIUS_M = 60      # a road segment within this distance of a spot is affected


class StreetRisk:
    def __init__(self, edges):
        """edges: the router's road segments (GeoDataFrame in config.CRS_METRIC, index = (u, v, key))."""
        n = pd.read_csv(S1_CSV, usecols=["lat", "lon", "s1_prob"])
        top = n[n.s1_prob >= n.s1_prob.quantile(1 - TOP_SHARE)].reset_index(drop=True)
        pts = gpd.GeoDataFrame(top, geometry=gpd.points_from_xy(top.lon, top.lat), crs="EPSG:4326")
        pts = gpd.sjoin(pts, labels.wards()[["ward", "geometry"]].to_crs("EPSG:4326"), predicate="within")
        pts = pts.drop(columns="index_right").reset_index(drop=True)
        self.spots = pd.DataFrame(pts[["lat", "lon", "ward", "s1_prob"]])

        buf = pts.to_crs(config.CRS_METRIC)
        buf["geometry"] = buf.geometry.buffer(RADIUS_M)
        e = edges[["geometry"]].copy()
        e["edge"] = list(e.index)
        hit = gpd.sjoin(buf[["ward", "geometry"]], e, predicate="intersects")
        self.ward_edges = hit.groupby("ward").edge.apply(set).to_dict()
        self.edge_ward = dict(zip(hit.edge, hit.ward))
        self.spot_on_road = np.zeros(len(pts), bool)
        self.spot_on_road[np.unique(hit.index.to_numpy())] = True

    def for_levels(self, levels):
        """levels: {ward: "high" | "medium" | "low"} -> segments to block, segments to slow, and the spots
        that touch the road network with their status, for the map."""
        blocked, slow = set(), set()
        for ward, lv in levels.items():
            if lv == "high":
                blocked |= self.ward_edges.get(ward, set())
            elif lv == "medium":
                slow |= self.ward_edges.get(ward, set())
        slow -= blocked
        st = self.spots.ward.map(lambda w: {"high": "red", "medium": "amber"}.get(levels.get(w)))
        show = st.notna().to_numpy() & self.spot_on_road
        spots = [{"lat": round(a, 5), "lon": round(o, 5), "status": s, "ward": w}
                 for a, o, s, w in zip(self.spots.lat[show], self.spots.lon[show], st[show], self.spots.ward[show])]
        return blocked, slow, spots
