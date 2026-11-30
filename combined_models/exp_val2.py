import numpy as np, pandas as pd, itertools
from sklearn.metrics import roc_auc_score, average_precision_score
from exp_common import load, mk, PE, VAL_FROM, TEST_FROM

df, COLS_E, NEW, S1I = load()
tr = df[df.date < VAL_FROM]; va = df[(df.date >= VAL_FROM) & (df.date < TEST_FROM)]

def ev(cols, p=PE, tag=""):
    m = mk(p).fit(tr[cols], tr.y)
    s = m.predict_proba(va[cols])[:, 1]
    ap = average_precision_score(va.y, s); auc = roc_auc_score(va.y, s)
    print(f"{tag:50s} val AP {ap:.4f}  AUC {auc:.4f}  nfeat {len(cols)}", flush=True)
    return ap

cands = ["own_fl_prev", "nb_fl_7d", "city_fl_7d"]
for r in range(1, 4):
    for combo in itertools.combinations(cands, r):
        ev(COLS_E + list(combo), tag="E + " + "+".join(combo))

# param re-tune on best feature set (grid from run.py) 
grid = [dict(num_leaves=15, learning_rate=.05, n_estimators=300, reg_lambda=1, min_child_samples=100),
        dict(num_leaves=31, learning_rate=.05, n_estimators=300, reg_lambda=5, min_child_samples=200),
        dict(num_leaves=7, learning_rate=.08, n_estimators=300, reg_lambda=1, min_child_samples=100),
        dict(num_leaves=15, learning_rate=.03, n_estimators=600, reg_lambda=1, min_child_samples=100),
        dict(num_leaves=7, learning_rate=.05, n_estimators=500, reg_lambda=2, min_child_samples=150)]
for i, p in enumerate(grid):
    ev(COLS_E + ["own_fl_prev"], p=p, tag=f"E+own_fl_prev param{i}")
