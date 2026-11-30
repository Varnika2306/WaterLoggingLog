"""Stage 1 (GraphSAGE node scores) + Stage 2 (ward-day model) ensemble, evaluated overall and per zone.
Usage: WL_DATA_ROOT=/path/to/team/repo python run_ensemble.py   (needs /tmp/fc_table.pkl from src.combined.build, or builds it)
"""
import os, json
import numpy as np, pandas as pd, geopandas as gpd, lightgbm as lgb
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score
from src import config, labels
from src.combined import build, metrics, recall_at_far, VAL_FROM, TEST_FROM

from exp_common import load_stage1_scores

P = config.CACHE_DIR / 'fc_table.pkl'
df = pd.read_pickle(P) if P.exists() else build()
df["drain_30d"] = df.dr_30d

# ---- Stage 1 node scores -> ward features
nodes = load_stage1_scores()
wards = labels.wards()
g = gpd.GeoDataFrame(nodes, geometry=gpd.points_from_xy(nodes.lon, nodes.lat), crs="EPSG:4326")
j = gpd.sjoin(g, wards[["ward", "geometry"]].to_crs("EPSG:4326"), predicate="within")
q90 = nodes.risk_score.quantile(.9)
agg = j.groupby("ward").risk_score.agg(s1_mean="mean", s1_max="max", s1_p90=lambda s: s.quantile(.9), s1_n="size")
agg["s1_hi_frac"] = j.assign(h=j.risk_score > q90).groupby("ward").h.mean()
agg = agg.reset_index()
print("wards with Stage 1 nodes:", len(agg), "of", wards.ward.nunique())
df = df.merge(agg, on="ward", how="left")
S1 = ["s1_mean", "s1_max", "s1_p90", "s1_hi_frac"]
for c in S1: df[c] = df[c].fillna(df[c].median())

meta = {"zone", "ward", "date", "n_flood", "n_drain", "n_other", "y", "cell", "sm"}
E = json.load(open(config.OUT_DIR / "params_4.json"))
# feature set E, as in run.py
BASE_RAIN = ["rain", "rain_lag1", "rain_3d", "rain_ante7", "peak", "peak_2d"]
BASE_STATIC = ["n_flood_pts", "flood_pts_per_km2", "hand_mean", "hand_lt2_frac", "twi_mean", "depression_depth_mean", "terrain_score_mean", "area_km2"]
BASE = BASE_RAIN + BASE_STATIC + ["drain_30d", "sm_prev", "month"]
RAINX = sorted(set([c for c in df.columns if c.startswith("rain_") and c not in ("rain_x_hand", "rain_x_pts")] + ["rain", "peak", "peak_2d", "rain_3d", "sm_prev", "sm_change", "days_dry", "month", "doy_sin", "doy_cos"]))
TERR = [c for c in df.columns if c not in meta and c not in RAINX and not c.startswith("s1_") and (c.endswith(("_mean", "_frac", "_min", "_max", "_p90", "_km2")) or c.startswith(("n_swd", "n_flood", "n_low", "swd_", "flood_pts")) or c in ("area_km2", "n_flood_pts"))]
TERR = [c for c in TERR if not c.startswith("rain") and c != "n_flood"] 
HIST = ["fl_7d", "fl_30d", "fl_90d", "fl_365d", "dr_7d", "dr_30d", "dr_90d", "ot_7d", "days_since_flood", "city_fl_prev", "nb_fl_prev", "nb_fl_3d"]
COLS_E = sorted(set(BASE + RAINX + TERR + HIST + ["rain_x_hand", "rain_x_pts"]))
COLS_F = COLS_E + S1
print("features E/F:", len(COLS_E), len(COLS_F))

tr = df[df.date < VAL_FROM]; va = df[(df.date >= VAL_FROM) & (df.date < TEST_FROM)]
te = df[df.date >= TEST_FROM].reset_index(drop=True); trva = df[df.date < TEST_FROM]
def mk(p): return lgb.LGBMClassifier(random_state=0, n_jobs=4, verbose=-1, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, **p)
pE = E["E. D + neighbour wards + city-wide previous day"]
def fit_pred(cols, fit, preds):
    m = mk(pE).fit(fit[cols], fit.y); return [m.predict_proba(d[cols])[:, 1] for d in preds]
vE, = fit_pred(COLS_E, tr, [va]); tE, = fit_pred(COLS_E, trva, [te])
vF, = fit_pred(COLS_F, tr, [va]); tF, = fit_pred(COLS_F, trva, [te])
r = lambda x: rankdata(x) / len(x)
# stage 1 alone: static ward score (mean of node scores)
vS, tS = va.s1_mean.to_numpy(), te.s1_mean.to_numpy()
# blend weight chosen on validation (2023) by average precision
ws = np.linspace(0, 1, 11)
vap = [average_precision_score(va.y, w * r(vE) + (1 - w) * r(vS)) for w in ws]
w = float(ws[int(np.argmax(vap))]); print("blend weight on Stage 2:", w)
tB = w * r(tE) + (1 - w) * r(tS)
models = {"Stage 1 alone (ward mean GraphSAGE score)": tS,
          "Stage 2 alone (combined ward-day model E, no Stage 1)": tE,
          f"Blend: rank average ({w:.1f} Stage 2 + {1-w:.1f} Stage 1)": tB,
          "Stacked: Stage 2 model + Stage 1 ward features": tF}
rows = [metrics(k, te, v) | {"n_flood_days": int(te.y.sum())} for k, v in models.items()]
res = pd.DataFrame(rows).round(3); print(res.to_string(index=False))
res.to_csv(config.OUT_DIR / "ensemble_metrics.csv", index=False)

# per zone
zr = []
for z, d in te.groupby("zone"):
    ix = d.index
    if d.y.sum() < 5: continue
    for k, v in models.items():
        s = np.asarray(v)[ix]
        zr.append({"zone": z, "model": k.split(":")[0].split(" (")[0], "flood_days": int(d.y.sum()), "auc": roc_auc_score(d.y, s), "avg_precision": average_precision_score(d.y, s)})
zr = pd.DataFrame(zr).round(3); zr.to_csv(config.OUT_DIR / "ensemble_by_zone.csv", index=False)
print(zr.pivot(index="zone", columns="model", values="auc").to_string())
print(zr.pivot(index="zone", columns="model", values="avg_precision").to_string())

# paired bootstrap over test months: stacked vs Stage 2 alone
rng = np.random.default_rng(0); mon = te.date.dt.to_period("M"); ms = mon.unique()
idx = {m: np.where(mon == m)[0] for m in ms}
dA, dP, dB = [], [], []
for _ in range(300):
    ii = np.concatenate([idx[m] for m in rng.choice(ms, len(ms))]); y = te.y.to_numpy()[ii]
    if y.sum() == 0: continue
    dA.append(roc_auc_score(y, tF[ii]) - roc_auc_score(y, tE[ii])); dP.append(average_precision_score(y, tF[ii]) - average_precision_score(y, tE[ii]))
    dB.append(roc_auc_score(y, tB[ii]) - roc_auc_score(y, tE[ii]))
ci = lambda a: [round(float(x), 4) for x in np.percentile(a, [2.5, 50, 97.5])]
boot = {"stacked_minus_stage2_auc": ci(dA), "stacked_minus_stage2_ap": ci(dP), "blend_minus_stage2_auc": ci(dB), "blend_weight_stage2": w}
print(boot); json.dump(boot, open(config.OUT_DIR / "ensemble_bootstrap.json", "w"), indent=1)
imp = pd.Series(mk(pE).fit(trva[COLS_F], trva.y).feature_importances_, COLS_F).sort_values(ascending=False)
imp.head(20).to_csv(config.OUT_DIR / "ensemble_feature_importance.csv", header=["split_count"])
print(imp.head(12).to_string())
te.assign(score_stage2=tE, score_stage1=tS, score_blend=tB, score_stacked=tF)[["date", "ward", "zone", "y", "score_stage2", "score_stage1", "score_blend", "score_stacked"]].to_csv(config.CACHE_DIR / "test_scores.csv", index=False)
