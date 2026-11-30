import sys, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from src import config
from src.combined import *

BASE_RAIN = ["rain", "rain_lag1", "rain_3d", "rain_ante7", "peak", "peak_2d"]
BASE_STATIC = ["n_flood_pts", "flood_pts_per_km2", "hand_mean", "hand_lt2_frac", "twi_mean", "depression_depth_mean", "terrain_score_mean", "area_km2"]
BASE = BASE_RAIN + BASE_STATIC + ["drain_30d", "sm_prev", "month"]
import os
P = str(config.CACHE_DIR / 'fc_table.pkl')
if os.path.exists(P): df=pd.read_pickle(P)
else:
    df = build(); df.to_pickle(P)
df["drain_30d"] = df.dr_30d
meta = {"zone", "ward", "date", "n_flood", "n_drain", "n_other", "y", "cell", "sm"}
RAINX = [c for c in df.columns if c.startswith("rain_") and c not in ("rain_x_hand", "rain_x_pts")] + ["rain", "peak", "peak_2d", "rain_3d", "sm_prev", "sm_change", "days_dry", "month", "doy_sin", "doy_cos"]
RAINX = sorted(set(RAINX))
TERR = [c for c in df.columns if c not in meta and c not in RAINX and (c.endswith(("_mean", "_frac", "_min", "_max", "_p90", "_km2")) or c.startswith(("n_swd", "n_flood", "n_low", "n_flood_", "swd_", "flood_pts")) or c in ("area_km2", "n_flood_pts"))]
TERR = [c for c in TERR if not c.startswith("rain") and c not in ("n_flood", "upstream_km2_mean") or c == "upstream_km2_mean"]
HIST = ["fl_7d", "fl_30d", "fl_90d", "fl_365d", "dr_7d", "dr_30d", "dr_90d", "ot_7d", "days_since_flood", "city_fl_prev", "nb_fl_prev", "nb_fl_3d"]
INTER = ["rain_x_hand", "rain_x_pts"]
sets = {"A. repo best (stage2 baseline features)": BASE,
        "B. A + rain history (lags 1-7, 14/30d totals)": BASE + [c for c in RAINX if c not in BASE],
        "C. B + richer terrain/drain (Stage-1-style)": sorted(set(BASE + RAINX + TERR)),
        "D. C + ward complaint history (past only)": sorted(set(BASE + RAINX + TERR + HIST[:9])),
        "E. D + neighbour wards + city-wide previous day": sorted(set(BASE + RAINX + TERR + HIST + INTER))}
tr = df[df.date < VAL_FROM]; va = df[(df.date >= VAL_FROM) & (df.date < TEST_FROM)]
te = df[df.date >= TEST_FROM]; trva = df[df.date < TEST_FROM]
import lightgbm as lgb
grid = [dict(num_leaves=15, learning_rate=.05, n_estimators=300, reg_lambda=1, min_child_samples=100),
        dict(num_leaves=31, learning_rate=.05, n_estimators=300, reg_lambda=5, min_child_samples=200),
        dict(num_leaves=7, learning_rate=.08, n_estimators=300, reg_lambda=1, min_child_samples=100)]
def mk(p): return lgb.LGBMClassifier(random_state=0, n_jobs=1, verbose=-1, subsample=0.8, subsample_freq=1, colsample_bytree=0.7, **p)
rows = []; best_p = {}
idx=int(sys.argv[1])
for name, cols in [list(sets.items())[idx]]:
    # tune on 2023 (train 2020-2022) by average precision
    sc = []
    for p in grid:
        m = mk(p).fit(tr[cols], tr.y)
        sc.append(average_precision_score(va.y, m.predict_proba(va[cols])[:, 1]))
    p = grid[int(np.argmax(sc))]; best_p[name] = p
    m = mk(p).fit(trva[cols], trva.y)
    s = m.predict_proba(te[cols])[:, 1]
    r = metrics(name, te, s); r["n_features"] = len(cols); r["val_ap_best"] = max(sc); rows.append(r)
    print(r, p, flush=True)
    if name.startswith("E"): np.save("outputs/scores_E.npy", s)
pd.DataFrame(rows).to_json(config.OUT_DIR / f'metrics_{idx}.json', orient='records')
json.dump(best_p, open(config.OUT_DIR / f'params_{idx}.json','w'))
