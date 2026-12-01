"""Honest baselines and temporally leak-free Stage 2 ablation.

Evaluates on the exact same Jan 2024 - Jun 2025 test set (trained 2020 - 2023):
  1. Trivial baselines:
     - Ward historical rate ("usual suspects" from 2020-2023)
     - Persistence only (city_fl_prev + own_fl_prev)
     - Month climatology (monthly flood rate from 2020-2023)
  2. Temporally leak-free Model E:
     - Drops static 2026 BBMP flood-point snapshot features
       (n_flood_pts, flood_pts_per_km2, n_flood_*, n_low_*, rain_x_pts)
  3. Full Model E (for direct side-by-side comparison)
"""
import json
import numpy as np
import pandas as pd
from exp_common import load, mk, PE, TEST_FROM
from src import config
from src.combined import metrics


def main():
    df2_path = config.CACHE_DIR / "df2.pkl"
    colsets_path = config.CACHE_DIR / "colsets.json"
    if df2_path.exists() and colsets_path.exists():
        df = pd.read_pickle(df2_path)
        COLS_E = json.load(open(colsets_path))["COLS_E"]
    else:
        df, COLS_E, NEW, S1I = load()
        df.to_pickle(df2_path)
        json.dump({"COLS_E": COLS_E, "NEW": NEW, "S1I": S1I}, open(colsets_path, "w"))

    trva = df[df.date < TEST_FROM].copy()
    te = df[df.date >= TEST_FROM].reset_index(drop=True).copy()

    # 1. Trivial baselines (fit strictly on 2020-2023)
    ward_rate = trva.groupby("ward")["y"].mean()
    s_ward = te["ward"].map(ward_rate).fillna(trva["y"].mean()).to_numpy()

    month_rate = trva.groupby("month")["y"].mean()
    s_month = te["month"].map(month_rate).fillna(trva["y"].mean()).to_numpy()

    # Persistence only: LightGBM on yesterday's city-wide + ward complaints
    pers_cols = ["city_fl_prev", "own_fl_prev", "nb_fl_prev"]
    m_pers = mk(PE).fit(trva[pers_cols], trva.y)
    s_pers = m_pers.predict_proba(te[pers_cols])[:, 1]

    # 2. Leak-free Model E (no static 2026 BBMP flood-point snapshot features)
    leak_cols = [
        c for c in COLS_E
        if c in ("n_flood_pts", "flood_pts_per_km2", "rain_x_pts")
        or c.startswith(("n_flood_", "n_low_"))
    ]
    COLS_E_LEAKFREE = [c for c in COLS_E if c not in leak_cols]
    print(f"Dropped {len(leak_cols)} static flood-point features: {sorted(leak_cols)}", flush=True)

    m_lf = mk(PE).fit(trva[COLS_E_LEAKFREE], trva.y)
    s_lf = m_lf.predict_proba(te[COLS_E_LEAKFREE])[:, 1]

    # 3. Full Model E
    m_e = mk(PE).fit(trva[COLS_E], trva.y)
    s_e = m_e.predict_proba(te[COLS_E])[:, 1]

    rows = [
        metrics("Baseline: Month climatology", te, s_month) | {"n_features": 1},
        metrics("Baseline: Ward historical rate (usual suspects)", te, s_ward) | {"n_features": 1},
        metrics("Baseline: Persistence only (prev-day complaints)", te, s_pers) | {"n_features": len(pers_cols)},
        metrics("Model E (leak-free: no static flood-point snapshot)", te, s_lf) | {"n_features": len(COLS_E_LEAKFREE)},
        metrics("Model E (full)", te, s_e) | {"n_features": len(COLS_E)},
    ]
    res = pd.DataFrame(rows).round(4)
    print("\n" + res.to_string(index=False), flush=True)
    out_csv = config.OUT_DIR / "baselines_and_leakfree.csv"
    res.to_csv(out_csv, index=False)
    print(f"\nSaved to {out_csv}", flush=True)

    # Also export compact 19 May 2025 + latest-date ward risk snapshot for server.py ML endpoint
    replay_day = pd.Timestamp("2025-05-19")
    rep = te[te.date == replay_day][["ward", "zone", "y", "rain", "rain_3d"]].copy()
    rep["prob_stage2"] = s_lf[te.date == replay_day]
    rep["prob_stage2_full"] = s_e[te.date == replay_day]
    rep = rep.sort_values("prob_stage2", ascending=False)
    rep.to_csv(config.OUT_DIR / "ml_replay_2025_05_19.csv", index=False)
    print(f"Saved 19 May 2025 ML ward replay ({len(rep)} wards) to {config.OUT_DIR / 'ml_replay_2025_05_19.csv'}", flush=True)

    # Every test day (Jan 2024 - Jun 2025) from the same leak-free model, for the dashboard's date picker.
    # y = 1 if the ward filed a flood complaint that day. Rounded to keep the file small.
    allp = te[["date", "ward", "y", "rain", "rain_3d"]].copy()
    allp["date"] = allp.date.dt.strftime("%Y-%m-%d")
    allp["rain"] = allp.rain.round(1)
    allp["rain_3d"] = allp.rain_3d.round(1)
    allp["prob"] = np.round(s_lf, 4)
    allp.to_csv(config.OUT_DIR / "ml_replay_test_days.csv", index=False)
    print(f"Saved leak-free predictions for {allp.date.nunique()} test days x {allp.ward.nunique()} wards "
          f"to {config.OUT_DIR / 'ml_replay_test_days.csv'}", flush=True)


if __name__ == "__main__":
    main()
