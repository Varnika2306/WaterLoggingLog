import pandas as pd, numpy as np, geopandas as gpd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from src import config, labels
t = pd.read_csv("/tmp/test_scores.csv", parse_dates=["date"])
w = t.groupby("ward").agg(zone=("zone","first"), floods=("y","sum"), s1=("score_stage1","mean"), s2=("score_stage2","mean")).reset_index()
rho1 = spearmanr(w.s1, w.floods); rho2 = spearmanr(w.s2, w.floods)
print("ward-level spearman (test-period flood days vs avg score): stage1 %.3f (p=%.3f), stage2 %.3f" % (rho1[0], rho1[1], rho2[0]))
pd.DataFrame({"measure":["spearman_stage1_vs_ward_flood_days","p_value","spearman_stage2_vs_ward_flood_days"],"value":[rho1[0],rho1[1],rho2[0]]}).round(4).to_csv(config.OUT_DIR/"ensemble_ward_level.csv",index=False)
wd = labels.wards().to_crs("EPSG:4326").merge(w[["ward","s1","s2","floods"]], on="ward")
fig, ax = plt.subplots(1, 3, figsize=(16, 5.5))
for a, c, ti in zip(ax, ["s1","s2","floods"], ["Stage 1: mean GraphSAGE node risk","Stage 2: mean predicted daily risk (test)","Actual flood complaint ward-days (test)"]):
    wd.plot(column=c, ax=a, cmap="YlOrRd", legend=True, edgecolor="grey", linewidth=.2); a.set_title(ti, fontsize=10); a.axis("off")
plt.tight_layout(); plt.savefig(config.OUT_DIR/"ward_risk_maps.png", dpi=130)
m = pd.read_csv(config.OUT_DIR/"ensemble_metrics.csv"); z = pd.read_csv(config.OUT_DIR/"ensemble_by_zone.csv")
p = z.pivot(index="zone", columns="model", values="auc")
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
p.plot.bar(ax=ax[0]); ax[0].set_ylim(.4, .9); ax[0].set_title("Test AUC by zone"); ax[0].legend(fontsize=7); ax[0].tick_params(axis="x", rotation=45)
ax[1].bar(range(len(m)), m.auc); ax[1].set_xticks(range(len(m))); ax[1].set_xticklabels(["Stage 1","Stage 2","Blend","Stacked"]); ax[1].set_ylim(.4,.9); ax[1].set_title("Overall test AUC")
plt.tight_layout(); plt.savefig(config.OUT_DIR/"ensemble_auc.png", dpi=130)
