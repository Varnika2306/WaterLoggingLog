import numpy as np, pandas as pd, json
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.isotonic import IsotonicRegression
from exp_common import load, mk, PE, VAL_FROM, TEST_FROM
from src import config
from src.combined import metrics

df2_path = config.CACHE_DIR / 'df2.pkl'
colsets_path = config.CACHE_DIR / 'colsets.json'
if not df2_path.exists() or not colsets_path.exists():
    df, COLS_E, NEW, S1I = load()
    df.to_pickle(df2_path)
    json.dump({'COLS_E': COLS_E, 'NEW': NEW, 'S1I': S1I}, open(colsets_path, 'w'))
else:
    df = pd.read_pickle(df2_path)
    COLS_E = json.load(open(colsets_path))['COLS_E']
COLS_FULL = COLS_E + ["own_fl_prev"]
COLS_KEEP = json.load(open(config.CACHE_DIR / 'cols.json'))['cols_kept']
tr = df[df.date < VAL_FROM]; va = df[(df.date >= VAL_FROM) & (df.date < TEST_FROM)]
te = df[df.date >= TEST_FROM].reset_index(drop=True); trva = df[df.date < TEST_FROM]

# 1) pruned vs full on validation (selection happens here, on val only)
m_full = mk(PE).fit(tr[COLS_FULL], tr.y); v_full = m_full.predict_proba(va[COLS_FULL])[:, 1]
m_keep = mk(PE).fit(tr[COLS_KEEP], tr.y); v_keep = m_keep.predict_proba(va[COLS_KEEP])[:, 1]
ap_full = average_precision_score(va.y, v_full); ap_keep = average_precision_score(va.y, v_keep)
print(f"val AP full {ap_full:.4f} ({len(COLS_FULL)} feat) | pruned {ap_keep:.4f} ({len(COLS_KEEP)} feat)", flush=True)
COLS = COLS_FULL if ap_full >= ap_keep else COLS_KEEP
print("FINAL uses", "full" if ap_full >= ap_keep else "pruned", len(COLS), "features", flush=True)

# 2) single test evaluation: E baseline vs final
mE = mk(PE).fit(trva[COLS_E], trva.y); tE = mE.predict_proba(te[COLS_E])[:, 1]
mF = mk(PE).fit(trva[COLS], trva.y); tF = mF.predict_proba(te[COLS])[:, 1]
rows = [metrics("E baseline (previous best)", te, tE), metrics("Final: E + own previous-day flood", te, tF)]
res = pd.DataFrame(rows).round(4); print(res.to_string(index=False), flush=True)
res.to_csv("outputs/improvements_metrics.csv", index=False)

# per-zone
zr = []
for z, d in te.groupby("zone"):
    if d.y.sum() < 5: continue
    ix = d.index.to_numpy()
    for name, s in [("E baseline", tE), ("Final", tF)]:
        zr.append({"zone": z, "model": name, "flood_days": int(d.y.sum()),
                   "auc": round(roc_auc_score(d.y, s[ix]), 3), "avg_precision": round(average_precision_score(d.y, s[ix]), 4)})
zdf = pd.DataFrame(zr); zdf.to_csv("outputs/improvements_by_zone.csv", index=False)
print(zdf.pivot(index="zone", columns="model", values="auc").to_string(), flush=True)

# 3) bootstrap: final minus baseline over test months
rng = np.random.default_rng(0); mon = te.date.dt.to_period("M"); ms = mon.unique()
idx = {m_: np.where(mon == m_)[0] for m_ in ms}; dA, dP = [], []
for _ in range(300):
    ii = np.concatenate([idx[m_] for m_ in rng.choice(ms, len(ms))]); y = te.y.to_numpy()[ii]
    if y.sum() == 0: continue
    dA.append(roc_auc_score(y, tF[ii]) - roc_auc_score(y, tE[ii]))
    dP.append(average_precision_score(y, tF[ii]) - average_precision_score(y, tE[ii]))
ci = lambda a: [round(float(x), 4) for x in np.percentile(a, [2.5, 50, 97.5])]
boot = {"final_minus_E_auc": ci(dA), "final_minus_E_ap": ci(dP)}
print(boot, flush=True); json.dump(boot, open("outputs/improvements_bootstrap.json", "w"), indent=1)

# 4) calibration: isotonic fitted on val scores (model trained on 2020-2022 only), applied to test scores
m_cal = mk(PE).fit(tr[COLS], tr.y); v_cal = m_cal.predict_proba(va[COLS])[:, 1]
iso = IsotonicRegression(out_of_bounds="clip").fit(v_cal, va.y)
tF_c = iso.predict(tF)
b0 = brier_score_loss(te.y, tF); b1 = brier_score_loss(te.y, tF_c)
print(f"brier raw {b0:.5f} -> calibrated {b1:.5f}", flush=True)
qs = np.quantile(tF, np.linspace(0, 1, 21))
cal = []
for lo, hi in zip(qs[:-1], qs[1:]):
    msk = (tF >= lo) & (tF <= hi)
    if msk.sum() > 100:
        cal.append({"pred_raw": float(tF[msk].mean()), "pred_cal": float(tF_c[msk].mean()), "actual": float(te.y[msk].mean()), "n": int(msk.sum())})
pd.DataFrame(cal).to_csv("outputs/calibration_bins.csv", index=False)

# 5) top-k alerts per day
def topk(s, k):
    d = te.assign(s=s)
    hit = d.groupby("date", group_keys=False).apply(lambda g: g.nlargest(k, "s").y.sum(), include_groups=False).sum()
    return int(hit), int(te.y.sum())
tk = [{"model": n, "k": k, "caught": topk(s, k)[0], "of": int(te.y.sum())} for n, s in [("E baseline", tE), ("Final", tF)] for k in [5, 10, 20]]
tkd = pd.DataFrame(tk); tkd["recall"] = (tkd.caught / tkd.of).round(3)
print(tkd.to_string(index=False), flush=True); tkd.to_csv("outputs/alert_topk.csv", index=False)

te.assign(score_E=tE, score_final=tF, score_final_cal=tF_c)[["date", "ward", "zone", "y", "score_E", "score_final", "score_final_cal"]].to_csv(config.CACHE_DIR / "final_scores.csv", index=False)
json.dump({"final_cols": COLS, "val_ap_full": ap_full, "val_ap_pruned": ap_keep, "brier_raw": b0, "brier_cal": b1}, open(config.CACHE_DIR / "final_meta.json", "w"))
print("DONE", flush=True)
