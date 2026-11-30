import json
import numpy as np, pandas as pd, geopandas as gpd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from src import config, labels
OUT = config.OUT_DIR

t = pd.read_csv("/tmp/final_scores.csv", parse_dates=["date"])
w = t.groupby("ward").agg(zone=("zone","first"), floods=("y","sum"), s2=("score_E","mean")).reset_index()
nodes = pd.read_csv("data_small/stage1_node_risk_scores.csv")
g = gpd.GeoDataFrame(nodes, geometry=gpd.points_from_xy(nodes.lon, nodes.lat), crs="EPSG:4326")
wards = labels.wards()
j = gpd.sjoin(g, wards[["ward","geometry"]], predicate="within")
s1 = j.groupby("ward").risk_score.mean().rename("s1").reset_index()
w = w.merge(s1, on="ward")
rho1 = spearmanr(w.s1, w.floods); rho2 = spearmanr(w.s2, w.floods)
print("spearman s1 %.3f (p=%.3g) s2 %.3f" % (rho1[0], rho1[1], rho2[0]))

# 1) ward maps: stage1, stage2, actual
wd = wards.to_crs("EPSG:4326").merge(w[["ward","s1","s2","floods"]], on="ward")
fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
for a, c, ti in zip(ax, ["s1","s2","floods"], ["Stage 1: mean GraphSAGE node risk","Stage 2 (model E): mean predicted daily risk (test)","Actual flood complaint ward-days (test)"]):
    wd.plot(column=c, ax=a, cmap="YlOrRd", legend=True, edgecolor="grey", linewidth=.2); a.set_title(ti, fontsize=10); a.axis("off")
plt.tight_layout(); plt.savefig(OUT/"ward_risk_maps.png", dpi=130); plt.close()

# 2) per-zone AUC bars, E vs final + stage1-alone from earlier run
z = pd.read_csv(OUT/"improvements_by_zone.csv")
p = z.pivot(index="zone", columns="model", values="auc")
fig, ax = plt.subplots(figsize=(9, 4.2))
p.plot.bar(ax=ax); ax.set_ylim(.7, .85); ax.set_title("Test AUC by zone: previous best (E) vs improvement candidate")
ax.tick_params(axis="x", rotation=30); ax.legend(fontsize=9)
plt.tight_layout(); plt.savefig(OUT/"improvements_by_zone.png", dpi=130); plt.close()

# 3) feature importance (permutation on validation)
imp = pd.read_csv(OUT/"permutation_importance_val.csv").head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(imp.feature, imp.ap_drop, xerr=imp.sd, color="#3b7dd8")
ax.set_title("Permutation importance (drop in validation average precision), top 20")
plt.tight_layout(); plt.savefig(OUT/"feature_importance.png", dpi=130); plt.close()

# 4) calibration reliability
cal = pd.read_csv(OUT/"calibration_bins.csv")
fig, ax = plt.subplots(figsize=(5.5, 5))
ax.plot([0, cal.pred_cal.max()], [0, cal.pred_cal.max()], "k--", lw=1)
ax.plot(cal.pred_cal, cal.actual, "o-", label="isotonic-calibrated")
ax.plot(cal.pred_raw, cal.actual, "s--", label="raw", alpha=.6)
ax.set_xlabel("predicted probability"); ax.set_ylabel("actual flood frequency"); ax.legend()
ax.set_title("Reliability on test period")
plt.tight_layout(); plt.savefig(OUT/"calibration.png", dpi=130); plt.close()

# 5) weekly timeline: predicted vs actual
tw = t.set_index("date").groupby(pd.Grouper(freq="W")).agg(actual=("y","sum"), pred=("score_E","sum"))
fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(tw.index, tw.actual, label="actual flood ward-days / week", color="#d95f02")
ax.plot(tw.index, tw.pred, label="predicted (sum of probabilities) / week", color="#1b9e77", alpha=.85)
ax.legend(); ax.set_title("Model E on the test period: predicted vs actual waterlogging complaints")
plt.tight_layout(); plt.savefig(OUT/"test_timeline.png", dpi=130); plt.close()
print("figs done")
