"""Validation-only experiments: everything selected on 2023 (train 2020-2022). No test data touched."""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from exp_common import load, mk, PE, VAL_FROM, TEST_FROM

df, COLS_E, NEW, S1I = load()
tr = df[df.date < VAL_FROM]; va = df[(df.date >= VAL_FROM) & (df.date < TEST_FROM)]

def ev(cols, p=PE, spw=None, tag=""):
    m = mk(p, spw).fit(tr[cols], tr.y)
    s = m.predict_proba(va[cols])[:, 1]
    ap = average_precision_score(va.y, s); auc = roc_auc_score(va.y, s)
    print(f"{tag:55s} spw={str(spw):5s} val AP {ap:.4f}  AUC {auc:.4f}  nfeat {len(cols)}", flush=True)
    return ap, auc, s

# baseline E on validation
ev(COLS_E, tag="E baseline")
# imbalance: scale_pos_weight
for spw in [3, 10, 25, 50]:
    ev(COLS_E, spw=spw, tag="E + imbalance")
# new smoothing/neighbour features
ev(COLS_E + NEW, tag="E + new history/neighbour smoothing")
# each new feature alone (quick ablation on val)
for c in NEW:
    ev(COLS_E + [c], tag=f"E + {c}")
# stage1 static + interactions
ev(COLS_E + S1I, tag="E + stage1 static + rain interactions")
ev(COLS_E + ["rain3_x_s1mean", "rain3_x_s1hi", "rain_x_s1p90"], tag="E + stage1 rain interactions only")
# combined
ev(COLS_E + NEW + S1I, tag="E + new + stage1 all")
