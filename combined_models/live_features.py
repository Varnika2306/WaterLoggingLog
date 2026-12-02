"""Feature building for the live ward-day model, shared by training (live_model.py) and the dashboard
server (server.py), so both compute exactly the same inputs. Only numpy and pandas, no project imports.

Rain comes per 0.1 degree Open-Meteo cell ("12.9_77.6"); each ward uses its cell.
"""
import numpy as np
import pandas as pd

HISTORY_DAYS = 31  # days of rain behind each target day (enough for the 30-day antecedent total)

TERRAIN = ["area_km2", "depression_depth_mean", "hand_mean", "hand_min", "hand_lt2_frac", "slope_deg_mean",
           "terrain_score_mean", "terrain_score_p90", "tpi300_lt0_frac", "tpi_1000_mean", "tpi_300_mean",
           "twi_mean", "upstream_km2_mean", "upstream_max", "swd_primary_km_per_km2", "swd_secondary_km_per_km2"]
SEASON = ["month", "doy_sin", "doy_cos"]
RAIN = ["rain", "peak", "peak_2d"] + [f"rain_lag{k}" for k in range(1, 8)] + [
    "rain_3d", "rain_7d", "rain_ante7", "rain_ante14", "rain_ante30", "rain_max3", "days_dry", "sm_prev",
    "rain_x_hand"]
HIST = ["hist_fl_rate", "hist_fl_rate_wet", "hist_dr_rate"]
FEATURES = RAIN + SEASON + TERRAIN + HIST


def wide(long, col):
    """date x cell table on a continuous daily index."""
    w = long.pivot(index="date", columns="cell", values=col).sort_index()
    return w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="D"))


def fill_gaps(h):
    """A forecast hour missing in one cell takes the mean of the other cells at that hour, instead of
    counting as 0 mm (which would under-warn). Hours missing everywhere stay missing and the day drops out.
    Returns the filled table and how many cell-hours were filled."""
    h = h.copy()
    gaps = int(h.mm.isna().sum())
    for col in ("mm", "sm"):
        h[col] = h[col].fillna(h.groupby("time")[col].transform("mean"))
    return h, gaps - int(h.mm.isna().sum())


def daily_from_hourly(h):
    """Hourly long table (time, cell, mm, sm) -> wide daily rain total, peak hour and mean soil moisture.
    A day with any hour still missing gets no rain total (min_count), rather than a silent undercount."""
    h = h.assign(date=pd.to_datetime(h.time).dt.normalize())
    d = h.groupby(["cell", "date"]).agg(rain=("mm", "sum"), peak=("mm", "max"), sm=("sm", "mean"),
                                        hours=("mm", "size"), have=("mm", "count")).reset_index()
    d.loc[d.have < d.hours, ["rain", "peak"]] = np.nan
    d = d.drop(columns=["hours", "have"])
    return wide(d, "rain"), wide(d, "peak"), wide(d, "sm")


def rain_features(r, p, sm_prev):
    """r[j], p[j]: date x cell rain total / peak hour on the day j days before the target (j = 0 is the
    target day). sm_prev: soil moisture known before the day. Returns a long table (date, cell, features)."""
    f = {"rain": r[0], "peak": p[0], "peak_2d": np.maximum(p[0], p[1])}
    for k in range(1, 8):
        f[f"rain_lag{k}"] = r[k]
    f["rain_3d"] = r[0] + r[1] + r[2]
    f["rain_7d"] = sum(r[j] for j in range(7))
    f["rain_ante7"] = sum(r[j] for j in range(1, 8))
    f["rain_ante14"] = sum(r[j] for j in range(1, 15))
    f["rain_ante30"] = sum(r[j] for j in range(1, 31))
    f["rain_max3"] = np.maximum(np.maximum(r[0], r[1]), r[2])
    wet = np.stack([(r[j] > 1).to_numpy() for j in range(HISTORY_DAYS)])  # days since the last day over 1 mm
    f["days_dry"] = pd.DataFrame(np.where(wet.any(0), wet.argmax(0), HISTORY_DAYS), index=r[0].index,
                                 columns=r[0].columns)
    f["sm_prev"] = sm_prev
    long = pd.concat({k: v.stack(future_stack=True) for k, v in f.items()}, axis=1)
    long.index.names = ["date", "cell"]
    # a missing rain day anywhere in the window leaves NaN in the sums; drop those rows
    return long.dropna(subset=["rain", "rain_ante30", "peak_2d"]).reset_index()


def series_rain_features(R, P, SM):
    """Features from one continuous daily series (archive rain, or a live forecast with its past days)."""
    return rain_features([R.shift(j) for j in range(HISTORY_DAYS)], [P.shift(j) for j in range(2)], SM.shift(1))


def add_calendar(df):
    df["month"] = df.date.dt.month
    df["doy_sin"] = np.sin(2 * np.pi * df.date.dt.day_of_year / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df.date.dt.day_of_year / 365.25)
    return df


def with_rain(wards_by_day, rain_long):
    """Join per-cell rain features onto ward rows (needs columns date, cell, hand_lt2_frac)."""
    df = wards_by_day.merge(rain_long, on=["date", "cell"], how="inner")
    df["rain_x_hand"] = df.rain_3d * df.hand_lt2_frac
    return df


def live_rows(hourly, static, dates):
    """Model inputs for every ward on each target date, from an hourly forecast table that also covers the
    31 days before the first date. static: one row per ward (ward, zone, cell, terrain, history rates)."""
    R, P, SM = daily_from_hourly(fill_gaps(hourly)[0])
    rain = series_rain_features(R, P, SM)
    days = pd.DataFrame({"date": pd.to_datetime(list(dates))})
    rows = days.merge(static, how="cross")
    return add_calendar(with_rain(rows, rain))


DRY_MM = 1.0  # no High alert unless at least this much rain falls over the day and the 2 days before


def risk_level(p, high, medium, rain_3d=None):
    """Low / Medium / High from the model score. Wards with a high complaint history can pass the High
    level with no rain at all; those dry-day High alerts were right 3.7% of the time on 2024-25 (wet-day
    High: 11.6%), so without rain the level is capped at Medium."""
    lv = np.where(p >= high, "high", np.where(p >= medium, "medium", "low"))
    if rain_3d is not None:
        lv = np.where((lv == "high") & (np.asarray(rain_3d) < DRY_MM), "medium", lv)
    return lv
