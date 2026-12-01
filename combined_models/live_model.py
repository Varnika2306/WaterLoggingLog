"""Live ward-day flood model: uses only inputs that are known before the day, so it can run on a forecast.

The leak-free Model E (exp_baselines_leakfree.py) needs each ward's flood complaints from the previous days.
There is no live complaint feed, so this model drops them and keeps:
  - rain: the day's total and peak hour, the previous 7 days, 3/7-day totals, 7/14/30-day antecedent
    totals, dry spell length, soil moisture before the day
  - season: month and day of year
  - ward terrain and drains (from the DEM and the OpenCity drain layers), the same as Model E
  - ward history: each ward's flood-complaint rate over the training years (a fixed number per ward,
    known in advance). Training rows get rates from the other training years only, so a row never sees
    its own label.

Protocol, as for Model E: tune on 2023 (train 2020-2022), fit on 2020-2023, score once on Jan 2024 -
Jun 2025. Then score again on the forecasts Open-Meteo actually issued 0-3 days ahead (Previous Runs API,
available from Jan 2024): for lead L, days up to L before the target come from the run issued L days
before, older days from the archive. That is the real early-warning skill.

Note: for 2024-25 Open-Meteo's archive rain is its own stitched most-recent forecast (lead 0 equals the
archive exactly), so it is model rain, not gauge rain, and only leads 1-3 are a true forecast test.

    cd combined_models
    ..\\.venv\\Scripts\\python live_model.py

Writes models/live_model.txt (LightGBM), models/live_model.json (features, parameters, alert levels,
scores), models/live_ward_static.csv (per-ward inputs), outputs/live_model_metrics.csv and
outputs/live_model_storms.csv.
"""
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests
from sklearn.metrics import average_precision_score

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

from live_features import (DRY_MM, FEATURES, HIST, HISTORY_DAYS, RAIN, SEASON, TERRAIN, add_calendar,
                           daily_from_hourly, rain_features, risk_level, series_rain_features, wide, with_rain)
from src import config
from src.combined import TEST_FROM, VAL_FROM, metrics

HERE = Path(__file__).resolve().parent
MODELS = HERE / "models"
RAIN_HOURLY = config.ROOT / "data" / "rain" / "rain_hourly.csv"
PREV_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
PREV_CACHE = config.ROOT / "data" / "rain" / "previous_runs_cells.csv"
LEADS = (0, 1, 2, 3)
WET_MM = 10              # a "wet day" for the ward's rain sensitivity rate
TRAIN_YEARS = (2020, 2021, 2022, 2023)
# Alert levels are set on 2023 (model trained on 2020-2022): High is the score that only 5% of 2023 ward-days
# without a flood complaint reach, Medium 20%. So they are false-alarm budgets, not probabilities.
HIGH_FAR, MEDIUM_FAR = 0.05, 0.20
STORM_DAYS = ("2025-05-19", "2024-10-22")

GRID = [dict(num_leaves=15, learning_rate=.05, n_estimators=300, reg_lambda=1, min_child_samples=100),
        dict(num_leaves=31, learning_rate=.05, n_estimators=300, reg_lambda=5, min_child_samples=200),
        dict(num_leaves=7, learning_rate=.08, n_estimators=300, reg_lambda=1, min_child_samples=100)]


def alert_stats(d, s, high, medium):
    """Share of flood ward-days flagged (recall) and of dry ward-days flagged (false alarms) per level."""
    y = d.y.to_numpy() == 1
    lv = risk_level(s, high, medium, d.rain_3d.to_numpy())
    hi, mh = lv == "high", lv != "low"
    return {"high_recall": hi[y].mean(), "high_false_alarm": hi[~y].mean(),
            "high_precision": y[hi].mean() if hi.any() else np.nan,
            "medium_or_high_recall": mh[y].mean(), "medium_or_high_false_alarm": mh[~y].mean()}


def mk(p):
    return lgb.LGBMClassifier(random_state=0, n_jobs=4, verbose=-1, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.7, **p)


# ---------------- rain ----------------
def observed_daily():
    return daily_from_hourly(pd.read_csv(RAIN_HOURLY))


def forecast_daily(cells):
    """Daily rain total and peak hour from the run issued k days earlier, k = 0..3 (Feb 2024 - Jun 2025)."""
    if PREV_CACHE.exists():
        h = pd.read_csv(PREV_CACHE, parse_dates=["time"])
    else:
        var = lambda k: "precipitation" if k == 0 else f"precipitation_previous_day{k}"
        frames = []
        for start, end in [("2024-01-01", "2024-12-31"), ("2025-01-01", "2025-06-30")]:
            params = {"latitude": ",".join(c.split("_")[0] for c in cells),
                      "longitude": ",".join(c.split("_")[1] for c in cells),
                      "start_date": start, "end_date": end, "hourly": ",".join(var(k) for k in LEADS),
                      "timezone": "Asia/Kolkata"}
            for _ in range(4):
                r = requests.get(PREV_URL, params=params, timeout=180)
                if r.status_code == 200:
                    break
                time.sleep(20)  # the free tier rate-limits long requests
            r.raise_for_status()
            data = r.json()
            for cell, loc in zip(cells, data if isinstance(data, list) else [data]):
                f = pd.DataFrame({"time": pd.to_datetime(loc["hourly"]["time"]), "cell": cell})
                for k in LEADS:
                    f[f"lead{k}"] = loc["hourly"][var(k)]
                frames.append(f)
            print(f"  previous runs {start[:4]} fetched", flush=True)
        h = pd.concat(frames)
        h.to_csv(PREV_CACHE, index=False)
    h["date"] = h.time.dt.normalize()
    out = {}
    for k in LEADS:
        # a day only counts if all 24 hours were forecast
        g = h.groupby(["cell", "date"])[f"lead{k}"]
        d = pd.DataFrame({"rain": g.sum(min_count=24), "peak": g.max(), "n": g.count()}).reset_index()
        d.loc[d.n < 24, ["rain", "peak"]] = np.nan
        out[k] = (wide(d, "rain"), wide(d, "peak"))
    return out


def observed_rain_features():
    return series_rain_features(*observed_daily())


def lead_rain_features(lead, fc):
    """Rain as known `lead` days before the target: days d-lead..d from the run issued on day d-lead
    (forecast k = lead - j days ahead for day d-j), older days from the archive."""
    R, P, SM = observed_daily()
    idx = fc[0][0].index.union(R.index)
    R, P, SM = R.reindex(idx), P.reindex(idx), SM.reindex(idx)
    r = [(fc[lead - j][0].reindex(idx) if j <= lead else R).shift(j) for j in range(HISTORY_DAYS)]
    p = [(fc[lead - j][1].reindex(idx) if j <= lead else P).shift(j) for j in range(2)]
    return rain_features(r, p, SM.shift(lead + 1))  # soil moisture from the day before the forecast was issued


# ---------------- ward table ----------------
def ward_days():
    df = pd.read_pickle(config.CACHE_DIR / "fc_table.pkl")
    df = add_calendar(df[["date", "ward", "zone", "cell", "y", "n_drain"] + TERRAIN].copy())
    df["year"] = df.date.dt.year
    return df


def ward_rates(rows):
    g = rows.groupby("ward")
    wet = rows[rows.rain >= WET_MM].groupby("ward").y.mean()
    return pd.DataFrame({"hist_fl_rate": g.y.mean(), "hist_fl_rate_wet": wet,
                         "hist_dr_rate": g.n_drain.apply(lambda s: (s > 0).mean())})


def add_history(df, train_years):
    """Per-ward complaint rates from the training years. A training row gets the rates of the other
    training years only, so it never sees its own label. Other rows get the rates of all training years."""
    train = df[df.year.isin(train_years)]
    parts = []
    for y in train_years:
        rates = ward_rates(train[train.year != y])
        parts.append(df[df.year == y].drop(columns=HIST, errors="ignore").merge(rates, on="ward", how="left"))
    rest = df[~df.year.isin(train_years)].drop(columns=HIST, errors="ignore")
    full = ward_rates(train)
    parts.append(rest.merge(full, on="ward", how="left"))
    out = pd.concat(parts, ignore_index=True)
    out["hist_fl_rate_wet"] = out.hist_fl_rate_wet.fillna(out.hist_fl_rate)
    return out.sort_values(["date", "ward"]).reset_index(drop=True), full


# ---------------- main ----------------
def main():
    MODELS.mkdir(exist_ok=True)
    base = ward_days()
    obs = with_rain(base, observed_rain_features())
    print(f"ward-days with full rain history: {len(obs):,} ({obs.date.min():%d %b %Y} to {obs.date.max():%d %b %Y})",
          flush=True)

    # 1. tune on 2023, trained on 2020-2022
    tune, _ = add_history(obs[obs.date < TEST_FROM], (2020, 2021, 2022))
    tr, va = tune[tune.date < VAL_FROM], tune[tune.date >= VAL_FROM]
    val_ap = []
    for p in GRID:
        m = mk(p).fit(tr[FEATURES], tr.y)
        val_ap.append(average_precision_score(va.y, m.predict_proba(va[FEATURES])[:, 1]))
    params = GRID[int(np.argmax(val_ap))]
    print("validation AP per setting:", [round(a, 4) for a in val_ap], "->", params, flush=True)
    v = mk(params).fit(tr[FEATURES], tr.y).predict_proba(va[FEATURES])[:, 1]
    neg = v[va.y.to_numpy() == 0]
    high, medium = float(np.quantile(neg, 1 - HIGH_FAR)), float(np.quantile(neg, 1 - MEDIUM_FAR))
    print(f"alert levels from 2023: High >= {high:.4f}, Medium >= {medium:.4f}", flush=True)

    # 2. fit on 2020-2023, score once on the test period with measured rain
    full, rates = add_history(obs, TRAIN_YEARS)
    trva, te = full[full.date < TEST_FROM], full[full.date >= TEST_FROM].reset_index(drop=True)
    model = mk(params).fit(trva[FEATURES], trva.y)
    score = lambda name, d, s: metrics(name, d, s) | alert_stats(d, s, high, medium)
    rows = [score("Live model, archive rain (perfect forecast)", te, model.predict_proba(te[FEATURES])[:, 1])]
    rows.append(metrics("Baseline: ward history rate only", te, te.hist_fl_rate.to_numpy()))
    rain_only = mk(params).fit(trva[RAIN + SEASON], trva.y)
    rows.append(metrics("Baseline: rain + season only", te, rain_only.predict_proba(te[RAIN + SEASON])[:, 1]))
    for r in rows:
        r["rain_source"], r["period"], r["n_rows"] = "archive", "Jan 2024 - Jun 2025", len(te)

    # 3. score on the forecasts actually issued 0-3 days ahead (Feb 2024 onwards)
    fc = forecast_daily(sorted(base.cell.unique()))
    hist_cols = ["date", "ward"] + HIST
    common = None
    lead_sets = {}
    for lead in LEADS:
        d = with_rain(base[base.date >= TEST_FROM], lead_rain_features(lead, fc))
        d = d.merge(te[hist_cols], on=["date", "ward"], how="inner")
        lead_sets[lead] = d
        keys = set(zip(d.date, d.ward))
        common = keys if common is None else common & keys
    key = lambda d: pd.Series(list(zip(d.date, d.ward)), index=d.index).isin(common)
    te_common = te[key(te)].reset_index(drop=True)
    period = f"{te_common.date.min():%b %Y} - {te_common.date.max():%b %Y}"
    r = score("Live model, archive rain (same days as forecasts)", te_common,
                model.predict_proba(te_common[FEATURES])[:, 1])
    rows.append(r | {"rain_source": "archive", "period": period, "n_rows": len(te_common)})
    storms = []
    for lead in LEADS[1:]:  # lead 0 is the archive itself (see the docstring)
        d = lead_sets[lead]
        d = d[key(d)].sort_values(["date", "ward"]).reset_index(drop=True)
        s = model.predict_proba(d[FEATURES])[:, 1]
        r = score(f"Live model, forecast issued {lead} day{'s' if lead != 1 else ''} ahead", d, s)
        rows.append(r | {"rain_source": f"forecast lead {lead}", "period": period, "n_rows": len(d)})
        for day in STORM_DAYS:  # what the dashboard would have shown before the two biggest storms
            m = (d.date == day).to_numpy()
            lv = risk_level(s[m], high, medium, d.rain_3d.to_numpy()[m])
            yy = d.y.to_numpy()[m] == 1
            storms.append({"date": day, "lead_days": lead, "forecast_rain_mm": round(float(d.rain[m].mean()), 1),
                           "high": int((lv == "high").sum()), "high_reported": int(yy[lv == "high"].sum()),
                           "medium": int((lv == "medium").sum()), "medium_reported": int(yy[lv == "medium"].sum()),
                           "wards_reported": int(yy.sum())})
    st = pd.DataFrame(storms).sort_values(["date", "lead_days"], ascending=[False, True])
    st.to_csv(config.OUT_DIR / "live_model_storms.csv", index=False)
    print(st.to_string(index=False), flush=True)

    res = pd.DataFrame(rows).round(4)
    res.to_csv(config.OUT_DIR / "live_model_metrics.csv", index=False)
    show = ["model", "auc", "within_day_auc", "high_recall", "high_false_alarm", "medium_or_high_recall",
            "medium_or_high_false_alarm"]
    print(res[show].to_string(index=False), flush=True)

    # 4. save the tested model and what the server needs to run it
    model.booster_.save_model(str(MODELS / "live_model.txt"))
    static = base.drop_duplicates("ward")[["ward", "zone", "cell"] + TERRAIN].merge(rates, on="ward", how="left")
    static["hist_fl_rate_wet"] = static.hist_fl_rate_wet.fillna(static.hist_fl_rate)
    static.to_csv(MODELS / "live_ward_static.csv", index=False)
    imp = pd.Series(model.booster_.feature_importance("gain"), index=FEATURES).sort_values(ascending=False)
    meta = {
        "features": FEATURES, "params": params, "trained_on": "2020-02-08 to 2023-12-31 (ward-days with 31 days of rain behind them)",
        "n_train_rows": int(len(trva)), "n_train_positive": int(trva.y.sum()),
        "history_rates_from": "2020-2023 complaints", "wet_day_mm": WET_MM, "history_days": HISTORY_DAYS,
        "risk_levels": {"high": round(high, 5), "medium": round(medium, 5), "high_false_alarm_2023": HIGH_FAR,
                        "medium_false_alarm_2023": MEDIUM_FAR, "no_high_below_rain_3d_mm": DRY_MM},
        "test_metrics": res.to_dict("records"), "storm_days": st.to_dict("records"),
        "top_features_by_gain": imp.head(12).round(1).to_dict(),
    }
    (MODELS / "live_model.json").write_text(json.dumps(meta, indent=1, default=str))
    print("\nTop features:", ", ".join(imp.head(10).index), flush=True)
    print(f"saved {MODELS / 'live_model.txt'}", flush=True)


if __name__ == "__main__":
    main()
