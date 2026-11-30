"""Route-risk demo: safest vs fastest route on a flood-risk day.

Ward-day flood risk (Stage 2, light version without terrain rasters) x within-ward Stage 1 street share
-> risk per road node -> edge cost = travel time * (1 + K * risk). Study area: ~11 x 11 km around
Koramangala / HSR / Silk Board / Indiranagar / Domlur (OSM drive network, downloaded with osmnx).
Usage: WL_DATA_ROOT=/path/to/team/repo python route_demo.py
"""
import os, json, random
import numpy as np, pandas as pd, geopandas as gpd, networkx as nx, osmnx as ox, lightgbm as lgb
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src import labels, rain_history, config

OUT = config.OUT_DIR
BBOX = (77.60, 12.89, 77.70, 12.99)  # left, bottom, right, top
K = 3.0           # how strongly risk is penalised
HI = 1.0          # node risk (relative to the day's 95th percentile) above this counts as "high risk"
TEST_FROM = "2024-01-01"

# ---------- 1. Stage 2 ward-day risk (history + rain + a little static info; no terrain rasters)
def history(df, nb):
    df = df.sort_values(["ward", "date"]).reset_index(drop=True)
    g = df.groupby("ward", sort=False)
    for col, tag in [("n_flood", "fl"), ("n_drain", "dr"), ("n_other", "ot")]:
        s = g[col].shift(1)
        for w in ([7, 30, 90, 365] if tag == "fl" else [7, 30, 90] if tag == "dr" else [7]):
            df[f"{tag}_{w}d"] = s.groupby(df.ward).transform(lambda x: x.rolling(w, min_periods=1).sum()).fillna(0)
    last = df.date.where(df.n_flood > 0)
    df["days_since_flood"] = (df.date - last.groupby(df.ward).transform(lambda x: x.shift(1).ffill())).dt.days.fillna(999).clip(upper=999)
    city = df.groupby("date").n_flood.sum().shift(1).reindex(df.date).to_numpy()
    df["city_fl_prev"] = np.nan_to_num(city)
    piv = df.pivot(index="date", columns="ward", values="n_flood").fillna(0)
    nbm = pd.DataFrame({w: piv[nb.get(w, [w])].mean(axis=1) for w in piv.columns}).shift(1).fillna(0)
    df = df.merge(nbm.stack().rename("nb_fl_prev").reset_index().rename(columns={"level_1": "ward"}), on=["date", "ward"], how="left")
    nb3 = nbm.rolling(3, min_periods=1).sum()
    df = df.merge(nb3.stack().rename("nb_fl_3d").reset_index().rename(columns={"level_1": "ward"}), on=["date", "ward"], how="left")
    return df

def rain_extra(daily):
    daily = daily.sort_values(["cell", "date"]).copy()
    c = daily.groupby("cell", sort=False)
    for k in [2, 3, 4, 5, 6, 7]:
        daily[f"rain_lag{k}"] = c.rain.shift(k).fillna(0)
    for w in [14, 30]:
        daily[f"rain_ante{w}"] = c.rain.transform(lambda s: s.shift(1).rolling(w, min_periods=1).sum()).fillna(0)
    daily["rain_7d"] = c.rain.transform(lambda s: s.rolling(7, min_periods=1).sum())
    daily["sm_change"] = daily.sm - c.sm.shift(1).bfill()
    return daily

def stage2():
    wards = labels.wards()
    wards["cell"] = [rain_history.cell_of(a, o) for a, o in zip(wards.lat, wards.lon)]
    m = wards.to_crs(config.CRS_METRIC).reset_index(drop=True)
    sj = gpd.sjoin(m[["geometry"]].assign(geometry=m.buffer(30)), m[["geometry"]], predicate="intersects")
    sj = sj[sj.index != sj.index_right]
    nb = {m.ward[i]: [m.ward[j] for j in g.index_right] for i, g in sj.groupby(sj.index)}
    df = history(labels.ward_days(), nb)
    df = df.merge(wards[["ward", "zone", "cell", "area_km2"]], on="ward")
    df = df.merge(rain_extra(rain_history.daily_features(wards)), on=["cell", "date"], how="left")
    pts = gpd.sjoin(labels.flood_points().to_crs("EPSG:4326"), wards[["ward", "geometry"]], predicate="within").ward.value_counts()
    df["flood_pts_per_km2"] = df.ward.map(pts).fillna(0) / df.area_km2
    df["month"] = df.date.dt.month
    df["doy_sin"] = np.sin(2 * np.pi * df.date.dt.dayofyear / 365.25); df["doy_cos"] = np.cos(2 * np.pi * df.date.dt.dayofyear / 365.25)
    meta = {"zone", "ward", "date", "n_flood", "n_drain", "n_other", "y", "cell"}
    cols = [c for c in df.columns if c not in meta]
    tr, te = df[df.date < TEST_FROM], df[df.date >= TEST_FROM].copy()
    p = dict(num_leaves=15, learning_rate=0.05, n_estimators=300, reg_lambda=1, min_child_samples=100)
    mdl = lgb.LGBMClassifier(random_state=0, n_jobs=1, verbose=-1, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, **p).fit(tr[cols], tr.y)
    te["score"] = mdl.predict_proba(te[cols])[:, 1]
    auc = roc_auc_score(te.y, te.score)
    print("stage2-light test AUC %.3f on %d ward-days (%d flood)" % (auc, len(te), te.y.sum()))
    return wards, te[["date", "ward", "y", "score", "n_flood"]], auc

wards, te, auc = stage2()

# ---------- 2. road graph, node risk
g_cache = str(config.CACHE_DIR / "g.graphml")
G = ox.load_graphml(g_cache) if os.path.exists(g_cache) else ox.graph_from_bbox(BBOX, network_type="drive")
G = ox.add_edge_speeds(G); G = ox.add_edge_travel_times(G)
nx_df = pd.DataFrame([{"osmid": n, "lon": d["x"], "lat": d["y"]} for n, d in G.nodes(data=True)])
ng = gpd.GeoDataFrame(nx_df, geometry=gpd.points_from_xy(nx_df.lon, nx_df.lat), crs="EPSG:4326")
ng = gpd.sjoin(ng, wards[["ward", "geometry"]], predicate="within", how="left").drop(columns="index_right")
import glob
s1 = pd.read_csv(sorted(glob.glob(str(config.OUT_DIR.parent / "data_small" / "*stage1_node_risk_scores.csv")))[0])  # web upload added an "N-" name prefix
tree = cKDTree(np.c_[s1.lon, s1.lat * 1.0])
d, i = tree.query(np.c_[ng.lon, ng.lat])
ng["s1"] = np.where(d < 0.002, s1.risk_score.to_numpy()[i], np.nan)  # ~200 m
print("OSM nodes %d, with ward %d, with Stage 1 score %d" % (len(ng), ng.ward.notna().sum(), ng.s1.notna().sum()))
ng["s1"] = ng.s1.fillna(ng.s1.median())
ng["share"] = ng.s1 / ng.groupby("ward").s1.transform("mean").fillna(ng.s1.mean())   # 1 = ward average
flood_pts = labels.flood_points().to_crs("EPSG:4326")
fp = np.c_[flood_pts.geometry.x, flood_pts.geometry.y]
ptree = cKDTree(fp)

def node_risk(day):
    r = te[te.date == day].set_index("ward").score
    ng["p"] = ng.ward.map(r).fillna(0)
    ng["risk"] = ng.p * ng.share
    return ng.set_index("osmid").risk

REF = None
def prep(day):
    global REF
    r = node_risk(day)
    if REF is None: REF = r.quantile(.95)  # one fixed scale (set on the flood day) so a dry day really looks low-risk
    ref = REF
    rn = (r / ref)
    H = G.copy()
    for u, v, k, dd in H.edges(keys=True, data=True):
        er = 0.5 * (rn[u] + rn[v])
        dd["risk"] = er
        dd["cost"] = dd["travel_time"] * (1 + K * min(er, 3))
    return H, ref

def route_stats(H, path):
    L = T = hi = 0.0; rsum = 0.0
    pts = []
    for u, v in zip(path[:-1], path[1:]):
        dd = min(H[u][v].values(), key=lambda e: e["travel_time"])
        L += dd["length"]; T += dd["travel_time"]; rsum += dd["risk"] * dd["length"]
        if dd["risk"] > HI: hi += dd["length"]
        pts.append((H.nodes[u]["x"], H.nodes[u]["y"]))
    pts.append((H.nodes[path[-1]]["x"], H.nodes[path[-1]]["y"]))
    near = len(set(np.concatenate(ptree.query_ball_point(pts, 0.001)).astype(int))) if pts else 0  # ~100 m
    return {"km": L / 1000, "min": T / 60, "high_risk_km": hi / 1000, "mean_risk": rsum / max(L, 1), "official_flood_pts_within_100m": near}

def route_pair(H, o, dst):
    pf = nx.shortest_path(H, o, dst, weight="travel_time")
    ps = nx.shortest_path(H, o, dst, weight="cost")
    return pf, ps, route_stats(H, pf), route_stats(H, ps)

# ---------- 3. pick demo day: observed flood complaints in study-area wards on a day the model also ranked high
area_wards = set(ng.ward.dropna())
sub = te[te.ward.isin(area_wards)]
byday = sub.groupby("date").agg(flood_wards=("y", "sum"), mean_p=("score", "mean"), max_p=("score", "max")).reset_index()
day = byday.sort_values(["flood_wards", "mean_p"], ascending=False).iloc[0]
DAY = day.date
dry = byday[byday.mean_p <= byday.mean_p.quantile(.2)].iloc[0].date
print("flood-risk day:", DAY.date(), day.to_dict(), " dry day:", dry.date())
H, ref = prep(DAY)
Hd, refd = prep(dry)

# ---------- 4. many random pairs: honest aggregate
random.seed(1)
nodes = list(G.nodes)
xy = {n: (G.nodes[n]["x"], G.nodes[n]["y"]) for n in nodes}
def dist_km(a, b): return np.hypot((xy[a][0] - xy[b][0]) * 108, (xy[a][1] - xy[b][1]) * 111)
pairs = []
while len(pairs) < 120:
    a, b = random.sample(nodes, 2)
    if 4 <= dist_km(a, b) <= 9: pairs.append((a, b))
rows = []
for a, b in pairs:
    try: pf, ps, sf, ss = route_pair(H, a, b)
    except nx.NetworkXNoPath: continue
    rows.append({"o": a, "d": b, "fast_min": sf["min"], "safe_min": ss["min"], "fast_hi_km": sf["high_risk_km"], "safe_hi_km": ss["high_risk_km"],
                 "fast_pts": sf["official_flood_pts_within_100m"], "safe_pts": ss["official_flood_pts_within_100m"],
                 "fast_km": sf["km"], "safe_km": ss["km"], "same": pf == ps})
R = pd.DataFrame(rows)
R["extra_min"] = R.safe_min - R.fast_min
R["extra_pct"] = 100 * R.extra_min / R.fast_min
R.to_csv(OUT / "route_demo_pairs.csv", index=False)
changed = R[~R.same]
agg = {"flood_day": str(DAY.date()), "dry_day": str(dry.date()), "stage2_light_test_auc": round(auc, 3), "pairs": len(R),
       "pairs_where_route_changes": int(len(changed)),
       "median_extra_minutes_all": round(R.extra_min.median(), 2), "median_extra_pct_all": round(R.extra_pct.median(), 1),
       "median_extra_pct_changed": round(changed.extra_pct.median(), 1),
       "mean_high_risk_km_fast": round(R.fast_hi_km.mean(), 2), "mean_high_risk_km_safe": round(R.safe_hi_km.mean(), 2),
       "mean_official_flood_pts_near_fast": round(R.fast_pts.mean(), 2), "mean_official_flood_pts_near_safe": round(R.safe_pts.mean(), 2),
       "share_pairs_fewer_flood_pts": round(float((R.safe_pts < R.fast_pts).mean()), 2), "share_pairs_more_flood_pts": round(float((R.safe_pts > R.fast_pts).mean()), 2)}
# dry day check
chg_dry = 0
for a, b in pairs[:60]:
    try: pf, ps, _, _ = route_pair(Hd, a, b); chg_dry += pf != ps
    except nx.NetworkXNoPath: pass
agg["dry_day_pairs_where_route_changes_of_60"] = int(chg_dry)
print(json.dumps(agg, indent=1)); json.dump(agg, open(OUT / "route_demo_summary.json", "w"), indent=1)

# ---------- 5. showcase pair: biggest cut in high-risk km among routes costing <= 25% more time (picked from the sample above)
cand = R[(~R.same) & (R.extra_pct <= 25)].copy(); cand["gain"] = cand.fast_hi_km - cand.safe_hi_km
c = cand.sort_values("gain", ascending=False).iloc[0]
o, dst = int(c.o), int(c.d)
pf, ps, sf, ss = route_pair(H, o, dst)
print("showcase fast", sf, "\nshowcase safe", ss)
json.dump({"origin": [xy[o][1], xy[o][0]], "dest": [xy[dst][1], xy[dst][0]], "fastest": sf, "safe": ss}, open(OUT / "route_demo_showcase.json", "w"), indent=1)

fig, axes = plt.subplots(1, 2, figsize=(17, 8.5))
for ax, HH, ttl in [(axes[0], H, "Flood-risk day %s" % DAY.date()), (axes[1], Hd, "Dry day %s" % dry.date())]:
    segs, cols = [], []
    for u, v, dd in HH.edges(data=True):
        segs.append([(HH.nodes[u]["x"], HH.nodes[u]["y"]), (HH.nodes[v]["x"], HH.nodes[v]["y"])]); cols.append(dd["risk"])
    from matplotlib.collections import LineCollection
    lc = LineCollection(segs, array=np.clip(cols, 0, 2), cmap="YlOrRd", linewidths=0.7, clim=(0, 2)); ax.add_collection(lc)
    a_, b_ = nx.shortest_path(HH, o, dst, weight="travel_time"), nx.shortest_path(HH, o, dst, weight="cost")
    for p_, col, lab in [(a_, "tab:blue", "fastest"), (b_, "tab:green", "safer")]:
        ax.plot([HH.nodes[n]["x"] for n in p_], [HH.nodes[n]["y"] for n in p_], color=col, lw=3.2 if lab == "fastest" else 2.2, label=lab, alpha=.9)
    ax.scatter(fp[:, 0], fp[:, 1], s=14, c="k", marker="x", label="official flood points", zorder=5)
    ax.scatter(*xy[o], s=120, c="white", edgecolors="k", zorder=6, label="start"); ax.scatter(*xy[dst], s=120, c="k", zorder=6, label="end")
    ax.set_xlim(BBOX[0], BBOX[2]); ax.set_ylim(BBOX[1], BBOX[3]); ax.set_aspect(1.02); ax.set_title(ttl); ax.set_xticks([]); ax.set_yticks([])
axes[0].legend(loc="lower left")
fig.suptitle("Safer vs fastest route (road colour = relative flood risk; fastest %.1f min, safer %.1f min on the flood day)" % (sf["min"], ss["min"]))
fig.tight_layout(rect=(0, 0, 1, 0.96)); fig.savefig(OUT / "route_demo.png", dpi=110)
print("saved")
