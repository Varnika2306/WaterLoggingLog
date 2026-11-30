"""Shared setup for improvement experiments. All model selection on 2023 validation only."""
import os, json, glob
import numpy as np, pandas as pd, geopandas as gpd, lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score
from src import config, labels
from src.combined import metrics, recall_at_far, VAL_FROM, TEST_FROM, neighbours

def load_stage1_scores():
    """Load Stage 1 OOF node risk scores, preferring Improved GraphSAGE."""
    s1_oof = config.ROOT / "training" / "sage_improvements" / "results" / "oof_node_predictions.csv"
    if s1_oof.exists():
        df_s1 = pd.read_csv(s1_oof, usecols=["node_idx", "lon", "lat", "s1_prob"])
        return df_s1.rename(columns={"node_idx": "node_id", "s1_prob": "risk_score"})
    matches = sorted(glob.glob(str(config.OUT_DIR.parent / "data_small" / "*stage1_node_risk_scores.csv")))
    if not matches:
        raise FileNotFoundError("No Stage 1 node risk scores found.")
    return pd.read_csv(matches[0])

def load():
    fc_path = config.CACHE_DIR / 'fc_table.pkl'
    df = pd.read_pickle(fc_path); df["drain_30d"] = df.dr_30d
    nodes = load_stage1_scores()
    wards = labels.wards()
    g = gpd.GeoDataFrame(nodes, geometry=gpd.points_from_xy(nodes.lon, nodes.lat), crs="EPSG:4326")
    j = gpd.sjoin(g, wards[["ward", "geometry"]].to_crs("EPSG:4326"), predicate="within")
    q90 = nodes.risk_score.quantile(.9)
    agg = j.groupby("ward").risk_score.agg(s1_mean="mean", s1_max="max", s1_p90=lambda s: s.quantile(.9), s1_n="size")
    agg["s1_hi_frac"] = j.assign(h=j.risk_score > q90).groupby("ward").h.mean()
    agg = agg.reset_index()
    df = df.merge(agg, on="ward", how="left")
    S1 = ["s1_mean", "s1_max", "s1_p90", "s1_hi_frac"]
    for c in S1: df[c] = df[c].fillna(df[c].median())

    # --- new candidate features (all shifted: past only) ---
    df = df.sort_values(["ward", "date"]).reset_index(drop=True)
    gwd = df.groupby("ward", sort=False)
    df["own_fl_prev"] = gwd.n_flood.shift(1).fillna(0)
    # city-wide rolling sums (previous day only info)
    city = df.groupby("date").n_flood.sum()
    df["city_fl_3d"] = df.date.map(city.shift(1).rolling(3, min_periods=1).sum()).fillna(0)
    df["city_fl_7d"] = df.date.map(city.shift(1).rolling(7, min_periods=1).sum()).fillna(0)
    # neighbour flood history (rolling sums of the neighbour-mean series)
    nb = neighbours(wards)
    piv = df.pivot(index="date", columns="ward", values="n_flood").fillna(0)
    nbm = pd.DataFrame({w: piv[nb.get(w, [w])].mean(axis=1) for w in piv.columns}).shift(1).fillna(0)
    for w_, tag in [(7, "nb_fl_7d"), (30, "nb_fl_30d")]:
        r = nbm.rolling(w_, min_periods=1).sum()
        df = df.merge(r.stack().rename(tag).reset_index().rename(columns={"level_1": "ward"}), on=["date", "ward"], how="left")
    # neighbour rain (mean of neighbour wards' rain_3d): rain is per cell, map ward->cell rain_3d
    pivr = df.pivot(index="date", columns="ward", values="rain_3d").fillna(0)
    nbr = pd.DataFrame({w: pivr[nb.get(w, [w])].mean(axis=1) for w in pivr.columns})
    df = df.merge(nbr.stack().rename("nb_rain_3d").reset_index().rename(columns={"level_1": "ward"}), on=["date", "ward"], how="left")
    # Stage 1 x rain interactions: static risk only matters when it rains
    df["rain3_x_s1mean"] = df.rain_3d * df.s1_mean
    df["rain3_x_s1hi"] = df.rain_3d * df.s1_hi_frac
    df["rain_x_s1p90"] = df.rain * df.s1_p90
    df = df.sort_values(["date", "ward"]).reset_index(drop=True)

    meta = {"zone", "ward", "date", "n_flood", "n_drain", "n_other", "y", "cell", "sm"}
    BASE_RAIN = ["rain", "rain_lag1", "rain_3d", "rain_ante7", "peak", "peak_2d"]
    BASE_STATIC = ["n_flood_pts", "flood_pts_per_km2", "hand_mean", "hand_lt2_frac", "twi_mean", "depression_depth_mean", "terrain_score_mean", "area_km2"]
    BASE = BASE_RAIN + BASE_STATIC + ["drain_30d", "sm_prev", "month"]
    RAINX = sorted(set([c for c in df.columns if c.startswith("rain_") and c not in ("rain_x_hand", "rain_x_pts", "rain3_x_s1mean", "rain3_x_s1hi", "rain_x_s1p90")] + ["rain", "peak", "peak_2d", "rain_3d", "sm_prev", "sm_change", "days_dry", "month", "doy_sin", "doy_cos"]))
    TERR = [c for c in df.columns if c not in meta and c not in RAINX and not c.startswith("s1_") and (c.endswith(("_mean", "_frac", "_min", "_max", "_p90", "_km2")) or c.startswith(("n_swd", "n_flood", "n_low", "swd_", "flood_pts")) or c in ("area_km2", "n_flood_pts"))]
    TERR = [c for c in TERR if not c.startswith("rain") and c != "n_flood"]
    HIST = ["fl_7d", "fl_30d", "fl_90d", "fl_365d", "dr_7d", "dr_30d", "dr_90d", "ot_7d", "days_since_flood", "city_fl_prev", "nb_fl_prev", "nb_fl_3d"]
    COLS_E = sorted(set(BASE + RAINX + TERR + HIST + ["rain_x_hand", "rain_x_pts"]))
    NEW = ["own_fl_prev", "city_fl_3d", "city_fl_7d", "nb_fl_7d", "nb_fl_30d", "nb_rain_3d"]
    S1I = ["s1_mean", "s1_max", "s1_p90", "s1_hi_frac", "rain3_x_s1mean", "rain3_x_s1hi", "rain_x_s1p90"]
    return df, COLS_E, NEW, S1I

def mk(p, spw=None):
    kw = dict(random_state=0, n_jobs=4, verbose=-1, subsample=0.8, subsample_freq=1, colsample_bytree=0.7)
    if spw: kw["scale_pos_weight"] = spw
    return lgb.LGBMClassifier(**kw, **p)

PE = json.load(open(config.OUT_DIR / "params_4.json"))["E. D + neighbour wards + city-wide previous day"]
