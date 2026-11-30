"""Node/street-level test of Stage 1 within wards.
Node label: within 150 m of an official BBMP/KSRSAC flood point (same 399 points Stage 1 trained on;
scores are out-of-fold by zone, so the check is fair). Protocol: test period = Jan 2024-Jun 2025 for ward-day parts.
"""
import numpy as np, pandas as pd, geopandas as gpd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score
from src import labels, config
from exp_common import load_stage1_scores

nodes = load_stage1_scores()
wards = labels.wards()
g = gpd.GeoDataFrame(nodes, geometry=gpd.points_from_xy(nodes.lon, nodes.lat), crs="EPSG:4326")
j = gpd.sjoin(g, wards[["ward", "zone", "geometry"]], predicate="within").drop(columns="index_right")
pts = labels.flood_points()  # metric CRS
jm = j.to_crs(config.CRS_METRIC)
tree = cKDTree(np.c_[pts.geometry.x, pts.geometry.y])
d, _ = tree.query(np.c_[jm.geometry.x, np.full(len(jm), 0)] if False else np.c_[jm.geometry.x, jm.geometry.y])
j["y_node"] = (d <= 150).astype(int)
print("nodes", len(j), "labelled flood nodes", int(j.y_node.sum()), "(%.1f%%)" % (100 * j.y_node.mean()))

# 1) within-ward AUC of Stage 1 score vs node label
rows = []
for w_, d_ in j.groupby("ward"):
    if d_.y_node.sum() >= 3 and d_.y_node.sum() < len(d_) - 3:
        s = d_.risk_score.to_numpy(); y = d_.y_node.to_numpy()
        thr = np.quantile(s, 0.8)
        rows.append({"ward": w_, "zone": d_.zone.iloc[0], "n": len(d_), "n_pos": int(y.sum()),
                     "auc": roc_auc_score(y, s), "top20_capture": float(y[s >= thr].mean())})
ww = pd.DataFrame(rows)
print("\nwithin-ward AUC: wards %d, mean %.3f, median %.3f, share>0.5 %.2f" % (
    len(ww), ww.auc.mean(), ww.auc.median(), (ww.auc > .5).mean()))
print("top-20%% capture: mean %.3f (random = 0.20)" % ww.top20_capture.mean())
print(ww.groupby("zone").agg(wards=("ward", "size"), mean_auc=("auc", "mean"), capture=("top20_capture", "mean")).round(3).to_string())

# 2) node-day ranking on the test period: combined = ward-day risk (E) x within-ward share of Stage 1
t = pd.read_csv(config.CACHE_DIR / "final_scores.csv", parse_dates=["date"])  # test ward-days with score_E
j = j.merge(ww[["ward"]], on="ward", how="inner")
j["share"] = j.risk_score / j.groupby("ward").risk_score.transform("sum")
flood_days = t[t.y == 1][["date", "ward"]]
fd = flood_days.merge(t[["date", "ward", "score_E"]], on=["date", "ward"])
nd = fd.merge(j[["ward", "node_id", "y_node", "risk_score", "share"]], on="ward")
nd["s_comb"] = nd.score_E * nd.share
# within flooded ward on its flood day: does combined rank labelled nodes up? (uniform-in-ward baseline = 0.5)
aucs = []
for (dt, w_), d_ in nd.groupby(["date", "ward"]):
    if d_.y_node.sum() >= 1 and d_.y_node.sum() < len(d_):
        aucs.append(roc_auc_score(d_.y_node, d_.s_comb))
aucs = np.array(aucs)
print("\nnode-day test: %d flood ward-days (wards with node labels)" % len(aucs))
print("within-ward-day AUC of Stage2 x Stage1-share: mean %.3f median %.3f (Stage 2 alone = 0.500 uniform)" % (aucs.mean(), np.median(aucs)))
# top-20% city-wide capture on flood days vs all test days
thr_all = np.quantile(j.risk_score.to_numpy(), .8)  # static part identical; capture by s_comb within flood days
cap_f = np.mean([d_.y_node[d_.s_comb >= np.quantile(d_.s_comb, .8)].mean() for _, d_ in nd.groupby(["date", "ward"]) if d_.y_node.sum() >= 1])
print("within flooded wards, top-20%% of combined score captures %.3f of labelled nodes (random .20, static s1 %.3f)" % (cap_f, ww.top20_capture.mean()))

# 3) City-wide street-day test: on each test day with >=5 flood wards, rank ALL city streets
#    using (a) Stage 1 alone, (b) Stage 2 alone, (c) Stage 2 * Stage 1 share.
#    Evaluate against nodes in flooded wards that are also official flood-point nodes.
test_flood_days = t.groupby("date")["y"].sum()
eval_days = test_flood_days[test_flood_days >= 5].index
city_aucs = {"s1_only": [], "s2_only": [], "combined": []}
city_top5_cap = {"s1_only": [], "s2_only": [], "combined": []}
j_city = j[["ward", "node_id", "y_node", "risk_score", "share"]].copy()
for dt in eval_days:
    day_w = t[t.date == dt][["ward", "y", "score_E"]]
    day_nodes = j_city.merge(day_w, on="ward", how="inner")
    # Street-day positive: official flood-point node inside a ward that reported flooding that day
    y_sd = ((day_nodes["y"] == 1) & (day_nodes["y_node"] == 1)).astype(int).to_numpy()
    if y_sd.sum() < 5 or y_sd.sum() == len(y_sd):
        continue
    s1_s = day_nodes["risk_score"].to_numpy()
    s2_s = day_nodes["score_E"].to_numpy()
    cb_s = s2_s * day_nodes["share"].to_numpy()
    for name, sc in [("s1_only", s1_s), ("s2_only", s2_s), ("combined", cb_s)]:
        city_aucs[name].append(roc_auc_score(y_sd, sc))
        thr5 = np.quantile(sc, 0.95)
        city_top5_cap[name].append(float(y_sd[sc >= thr5].sum() / y_sd.sum()))

print(f"\ncity-wide street-day test ({len(city_aucs['combined'])} days with >=5 flood wards):")
for name in ["s1_only", "s2_only", "combined"]:
    print(f"  {name:10s}: mean AUC {np.mean(city_aucs[name]):.3f} | top-5% capture {np.mean(city_top5_cap[name]):.3f}")

j[["node_id", "ward", "y_node", "risk_score", "share"]].to_csv(config.OUT_DIR / "node_labels_scores.csv", index=False)
ww.to_csv(config.OUT_DIR / "node_level_within_ward.csv", index=False)
import json; json.dump({
    "within_ward_auc_mean": float(ww.auc.mean()),
    "within_ward_auc_median": float(ww.auc.median()),
    "top20_capture_mean": float(ww.top20_capture.mean()),
    "node_day_auc_mean": float(aucs.mean()),
    "node_day_auc_median": float(np.median(aucs)),
    "n_flood_ward_days": int(len(aucs)),
    "city_street_day_n_days": int(len(city_aucs["combined"])),
    "city_street_day_auc_s1_only": float(np.mean(city_aucs["s1_only"])),
    "city_street_day_auc_s2_only": float(np.mean(city_aucs["s2_only"])),
    "city_street_day_auc_combined": float(np.mean(city_aucs["combined"])),
    "city_street_day_top5_s1_only": float(np.mean(city_top5_cap["s1_only"])),
    "city_street_day_top5_s2_only": float(np.mean(city_top5_cap["s2_only"])),
    "city_street_day_top5_combined": float(np.mean(city_top5_cap["combined"])),
    "label_rule": "node within 150 m of an official flood point"
}, open(config.OUT_DIR / "node_level_metrics.json", "w"), indent=1)
print("DONE")
