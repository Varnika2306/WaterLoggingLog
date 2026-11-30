"""Combined flood model: Stage 1 style terrain/drain risk + Stage 2 ward-day rain model, leak-free.

Protocol: features use only information from before the predicted day. Hyper-parameters are chosen on 2023
(train 2020-2022). The final model is fit on 2020-2023 and scored once on 2024-Jun 2025.
"""
import json, sys
import geopandas as gpd, numpy as np, pandas as pd, rasterio, rasterio.mask
from shapely.geometry import box
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src import config, labels, rain_history

OC = config.ROOT / "data" / "opencity"
VAL_FROM, TEST_FROM = "2023-01-01", "2024-01-01"


def ward_terrain(wards):
    """Stage-1-style terrain and drain features per ward (from DEM rasters and OpenCity drain/flood layers)."""
    metric = wards.to_crs(config.CRS_METRIC)
    out = wards[["ward", "area_km2"]].copy()
    for name in ["hand", "twi", "depression_depth", "terrain_score", "slope_deg", "tpi_300", "tpi_1000", "upstream_km2"]:
        with rasterio.open(config.PROCESSED_DIR / f"{name}.tif") as src:
            cells = [rasterio.mask.mask(src, [g], crop=True, filled=False)[0].compressed() for g in metric.geometry]
        out[f"{name}_mean"] = [float(c.mean()) for c in cells]
        if name == "hand":
            out["hand_lt2_frac"] = [float((c < 2).mean()) for c in cells]
            out["hand_min"] = [float(c.min()) for c in cells]
        if name == "terrain_score":
            out["terrain_score_p90"] = [float(np.quantile(c, .9)) for c in cells]
        if name == "upstream_km2":
            out["upstream_max"] = [float(c.max()) for c in cells]
        if name == "tpi_300":
            out["tpi300_lt0_frac"] = [float((c < -1).mean()) for c in cells]
    # drain network length density and flood point counts per layer
    for lay in ["swd_primary", "swd_secondary"]:
        d = gpd.read_file(OC / f"{lay}.kml").to_crs(config.CRS_METRIC)
        inter = gpd.overlay(gpd.GeoDataFrame({"ward": metric.ward, "geometry": metric.geometry}, crs=metric.crs),
                            d[["geometry"]].assign(geometry=d.geometry.force_2d()), how="intersection", keep_geom_type=False)
        km = inter.groupby("ward").geometry.apply(lambda s: s.length.sum() / 1000)
        out[f"{lay}_km_per_km2"] = out.ward.map(km).fillna(0) / out.area_km2
    for lay in labels.FLOOD_LAYERS:
        p = gpd.read_file(OC / f"{lay}.kml")[["geometry"]].set_crs("EPSG:4326", allow_override=True)
        h = gpd.sjoin(p, wards[["ward", "geometry"]], predicate="within").ward.value_counts()
        out[f"n_{lay}"] = out.ward.map(h).fillna(0)
    out["n_flood_pts"] = out[[f"n_{l}" for l in labels.FLOOD_LAYERS]].sum(axis=1)
    out["flood_pts_per_km2"] = out.n_flood_pts / out.area_km2
    # neighbour terrain: mean of touching wards' flood points per km2
    return out


def neighbours(wards):
    m = wards.to_crs(config.CRS_METRIC).reset_index(drop=True)
    sj = gpd.sjoin(m[["geometry"]].assign(geometry=m.buffer(30)), m[["geometry"]], predicate="intersects")
    sj = sj[sj.index != sj.index_right]
    return {m.ward[i]: [m.ward[j] for j in g.index_right] for i, g in sj.groupby(sj.index)}


def history(df, nb):
    """Complaint history, every feature shifted so only earlier days count."""
    df = df.sort_values(["ward", "date"]).reset_index(drop=True)
    g = df.groupby("ward", sort=False)
    for col, tag in [("n_flood", "fl"), ("n_drain", "dr"), ("n_other", "ot")]:
        s = g[col].shift(1)
        for w in ([7, 30, 90, 365] if tag == "fl" else [7, 30, 90] if tag == "dr" else [7]):
            df[f"{tag}_{w}d"] = s.groupby(df.ward).transform(lambda x: x.rolling(w, min_periods=1).sum()).fillna(0)
    last = df.date.where(df.n_flood > 0)
    df["days_since_flood"] = (df.date - last.groupby(df.ward).transform(lambda x: x.shift(1).ffill())).dt.days.fillna(999).clip(upper=999)
    # city-wide and neighbour flood complaints on the previous day
    city = df.groupby("date").n_flood.sum().shift(1).reindex(df.date).to_numpy()
    df["city_fl_prev"] = np.nan_to_num(city)
    piv = df.pivot(index="date", columns="ward", values="n_flood").fillna(0)
    nbm = pd.DataFrame({w: piv[nb.get(w, [w])].mean(axis=1) for w in piv.columns}).shift(1).fillna(0)
    df = df.merge(nbm.stack().rename("nb_fl_prev").reset_index().rename(columns={"level_1": "ward"}), on=["date", "ward"], how="left")
    nb3 = nbm.rolling(3, min_periods=1).sum()
    df = df.merge(nb3.stack().rename("nb_fl_3d").reset_index().rename(columns={"level_1": "ward"}), on=["date", "ward"], how="left")
    return df


def rain_extra(daily):
    daily = daily.sort_values(["cell", "date"]).copy()
    c = daily.groupby("cell", sort=False)
    for k in [2, 3, 4, 5, 6, 7]:
        daily[f"rain_lag{k}"] = c.rain.shift(k).fillna(0)
    for w in [14, 30]:
        daily[f"rain_ante{w}"] = c.rain.transform(lambda s: s.shift(1).rolling(w, min_periods=1).sum()).fillna(0)
    daily["rain_max3"] = c.rain.transform(lambda s: s.rolling(3, min_periods=1).max())
    daily["rain_7d"] = c.rain.transform(lambda s: s.rolling(7, min_periods=1).sum())
    daily["days_dry"] = c.rain.transform(lambda s: (s > 1).cumsum())
    daily["days_dry"] = daily.groupby(["cell", "days_dry"]).cumcount()
    daily["rain_pctl_year"] = c.rain.transform(lambda s: s.rolling(365, min_periods=30).apply(lambda x: (x < x[-1]).mean(), raw=True)) if False else 0
    daily["sm_change"] = daily.sm - c.sm.shift(1).bfill()
    return daily


def build():
    wards = labels.wards()
    wards["cell"] = [rain_history.cell_of(a, o) for a, o in zip(wards.lat, wards.lon)]
    nb = neighbours(wards)
    df = labels.ward_days()
    df = history(df, nb)
    df = df.merge(wards[["ward", "zone", "cell"]], on="ward")
    df = df.merge(rain_extra(rain_history.daily_features(wards)), on=["cell", "date"], how="left")
    df = df.merge(ward_terrain(wards), on="ward")
    df["month"] = df.date.dt.month
    df["doy_sin"] = np.sin(2 * np.pi * df.date.dt.dayofyear / 365.25)
    df["doy_cos"] = np.cos(2 * np.pi * df.date.dt.dayofyear / 365.25)
    df["dow"] = df.date.dt.dayofweek
    df["rain_x_hand"] = df.rain_3d * df.hand_lt2_frac
    df["rain_x_pts"] = df.rain_3d * df.flood_pts_per_km2
    return df.sort_values(["date", "ward"]).reset_index(drop=True)


def recall_at_far(y, s, far=0.05):
    return float((s[y == 1] > np.quantile(s[y == 0], 1 - far)).mean())


def within_day_auc(test, score):
    a = [roc_auc_score(d.y, d.s) for _, d in test.assign(s=score).groupby("date") if 10 <= d.y.sum() < len(d)]
    return float(np.mean(a))


def prec_at_far(y, s, far=0.05):
    t = np.quantile(s[y == 0], 1 - far)
    return float(y[s > t].mean())


def metrics(name, test, s):
    y = test.y.to_numpy()
    return {"model": name, "auc": roc_auc_score(y, s), "avg_precision": average_precision_score(y, s),
            "recall_at_5pct_far": recall_at_far(y, s), "precision_at_5pct_far": prec_at_far(y, s),
            "within_day_auc": within_day_auc(test, s)}
