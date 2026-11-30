import numpy as np, pandas as pd, json
from sklearn.metrics import average_precision_score, roc_auc_score
from exp_common import load, mk, PE, VAL_FROM, TEST_FROM
from src import config

df2_path = config.CACHE_DIR / 'df2.pkl'
colsets_path = config.CACHE_DIR / 'colsets.json'
if not df2_path.exists() or not colsets_path.exists():
    df, COLS_E, NEW, S1I = load()
    df.to_pickle(df2_path)
    json.dump({'COLS_E': COLS_E, 'NEW': NEW, 'S1I': S1I}, open(colsets_path, 'w'))
else:
    df = pd.read_pickle(df2_path)
    COLS_E = json.load(open(colsets_path))['COLS_E']
COLS = COLS_E + ["own_fl_prev"]
tr = df[df.date < VAL_FROM]; va = df[(df.date >= VAL_FROM) & (df.date < TEST_FROM)]
m = mk(PE).fit(tr[COLS], tr.y)
base = average_precision_score(va.y, m.predict_proba(va[COLS])[:, 1])
rng = np.random.default_rng(0)
yv = va.y.to_numpy()
rows = []
for c in COLS:
    drops = []
    for rep in range(2):
        Xs = va[COLS].copy(); Xs[c] = rng.permutation(Xs[c].to_numpy())
        drops.append(base - average_precision_score(yv, m.predict_proba(Xs)[:, 1]))
    rows.append({"feature": c, "ap_drop": np.mean(drops), "sd": np.std(drops)})
imp = pd.DataFrame(rows).sort_values("ap_drop", ascending=False)
imp.to_csv("outputs/permutation_importance_val.csv", index=False)
pd.set_option("display.width", 200)
print("base val AP", round(base, 4))
print(imp.head(25).to_string(index=False))
print("...bottom:")
print(imp.tail(10).to_string(index=False))
keep = imp[imp.ap_drop > 0].feature.tolist()
json.dump({"cols_full": COLS, "cols_kept": keep}, open(config.CACHE_DIR / "cols.json", "w"))
print("kept", len(keep), "of", len(COLS))
