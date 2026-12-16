"""Production API & unified Expo Web server for Bengaluru Waterlogging Early-Warning.

    .venv\\Scripts\\python server.py      -> http://localhost:8000
"""
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import json
import os
import socket
import sys
import time
from typing import Literal, Optional, Tuple

import geopandas as gpd
import numpy as np
import lightgbm as lgb
import pandas as pd
import requests
import uvicorn
from fastapi import FastAPI, HTTPException, Request, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from sklearn.metrics import roc_auc_score

import config
from pipeline import drain_graph
from pipeline import rain as rainfeed
from pipeline import traffic, travel_time
from pipeline.live_traffic import LiveTrafficEngine
from pipeline.risk import DrainModel, rule_baseline
from pipeline.routing import PLACES, Router
from pipeline.traffic_sim import TrafficSimulator
from mlops import drift_report, metrics as mlops_metrics, validation as mlops_validation

sys.path.append(str(config.ROOT / "combined_models"))
import live_features  # noqa: E402  same feature code as combined_models/live_model.py

# The unified Expo web build (cd mobile && npm run export:web).
UNIFIED_WEB = config.ROOT / "mobile" / "dist"
IS_PROD = os.environ.get("WL_ENV", "").strip().lower() == "production"
# Hide the "Simulate drive" button in production by default (set WL_SHOW_SIMULATE_DRIVE=1 to enable).
SHOW_SIMULATE_DRIVE = os.environ.get("WL_SHOW_SIMULATE_DRIVE", "0" if IS_PROD else "1") == "1"
BOOT_TIME = time.time()
_WARMED_UP = False
OUTLOOK_DAYS = (1, 2, 3)
FORECAST_TTL_S = 1800

model = DrainModel()
router = Router()
live_traffic = LiveTrafficEngine(router.g)
traffic_sim = TrafficSimulator(router, live_traffic)  # OFF by default
culverts = {f"{u}-{v}": (u, v, label) for (u, v), label in model.culvert_options().items()}
_forecast = {"at": 0.0, "data": None}
_wards_geojson = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    warmup()
    yield


app = FastAPI(
    title="Bengaluru Waterlogging Early-Warning",
    docs_url=None if IS_PROD else "/docs",
    redoc_url=None if IS_PROD else "/redoc",
    openapi_url=None if IS_PROD else "/openapi.json",
    lifespan=lifespan,
)
# Compress JSON/GeoJSON responses (/api/assess, /api/drains, /api/wards) by ~70-85% for mobile networks.
app.add_middleware(GZipMiddleware, minimum_size=500)
# Permissive by default, so the Expo web build, a localtunnel URL and a phone on the same Wi-Fi all
# work out of the box. A deployment narrows it with e.g. WL_CORS_ORIGINS="https://app.example.com".
CORS_ORIGINS = [o.strip() for o in os.environ.get("WL_CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Sliding-window per-IP rate limit on compute/proxy/telemetry endpoints + security & cache headers.
RATE_LIMIT_RPM = int(os.environ.get("WL_RATE_LIMIT_RPM", "60"))
RATE_LIMIT_PATHS = (
    "/api/assess",
    "/api/geocode",
    "/api/reverse",
    "/api/navigation/step",
    "/api/telemetry/ping",
    "/api/traffic/sim",
)
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for", "")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


@app.middleware("http")
async def production_middleware(request: Request, call_next):
    path = request.url.path
    t0 = time.monotonic()
    if RATE_LIMIT_RPM > 0 and path in RATE_LIMIT_PATHS:
        ip = _client_ip(request)
        if ip not in ("127.0.0.1", "::1", "localhost") or os.environ.get("WL_RATE_LIMIT_LOCAL") == "1":
            now = time.monotonic()
            q = _rate_buckets[ip]
            while q and now - q[0] > 60.0:
                q.popleft()
            if len(q) >= RATE_LIMIT_RPM:
                return JSONResponse(
                    status_code=429,
                    content={"detail": "Rate limit exceeded. Please wait a moment and try again."},
                    headers={"Retry-After": "15"},
                )
            q.append(now)

    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    response.headers.setdefault("Permissions-Policy", "geolocation=(self)")
    if path.startswith("/_expo/static/"):
        response.headers.setdefault("Cache-Control", "public, max-age=31536000, immutable")
    elif path in ("/api/meta", "/api/drains", "/api/wards"):
        response.headers.setdefault("Cache-Control", "public, max-age=300")
    if path.startswith("/api/") and path != "/api/health":
        dur = time.monotonic() - t0
        mlops_metrics.observe_http(request.method, path, response.status_code, dur)
        print(f"[api] {request.method} {path} {response.status_code} {round(dur * 1000)}ms", flush=True)
    return response


@app.get("/metrics")
def prometheus_metrics():
    """Prometheus scrape endpoint for Grafana telemetry dashboards."""
    data, content_type = mlops_metrics.render_metrics()
    return Response(content=data, media_type=content_type)


@app.get("/api/mlops/drift")
def mlops_drift_status():
    """Return latest Evidently AI data & prediction drift summary."""
    summary = drift_report.load_latest_drift_summary()
    if summary is None:
        return {"status": "no_report_yet", "hint": "POST /api/mlops/drift/run or run python -m mlops.drift_report"}
    return summary


@app.post("/api/mlops/drift/run")
def mlops_drift_run():
    """Run an on-demand Evidently AI drift check against live ML ward predictions."""
    rows, _ = ml_live_rows()
    today_rows = rows[rows["day"] == 0] if "day" in rows.columns else rows
    return drift_report.run_drift_check(current_df=today_rows)


@app.get("/api/health")
def health():
    """Lightweight readiness & connectivity check for Azure Container Apps and mobile clients."""
    return {
        "status": "ok",
        "ready": _WARMED_UP,
        "env": "production" if IS_PROD else "development",
        "uptime_s": round(time.time() - BOOT_TIME, 1),
        "service": "waterlogging-engine",
        "places": len(PLACES),
        "show_simulate_drive": SHOW_SIMULATE_DRIVE,
    }


_geo_cache = {}
_GEO_HEADERS = {"User-Agent": "WaterLoggingLog-RVCE/1.0 (Bengaluru flood routing demo)"}


def _in_bbox(lat: float, lon: float) -> bool:
    b = config.BBOX
    return b["south"] <= lat <= b["north"] and b["west"] <= lon <= b["east"]


@app.get("/api/geocode")
def geocode(q: str, limit: int = 8):
    """Search any Bengaluru address, road, or landmark via OpenStreetMap Photon (Nominatim fallback)."""
    query = q.strip()
    if len(query) < 2:
        return {"results": []}
    limit = max(1, min(limit, 15))
    key = (query.lower(), limit)
    if key in _geo_cache:
        return {"results": _geo_cache[key]}

    results = []
    seen = set()

    def add_item(name: str, subtitle: str, lat: float, lon: float):
        if not _in_bbox(lat, lon):
            return
        dedup = (name.lower(), round(lat, 3), round(lon, 3))
        if dedup in seen:
            return
        seen.add(dedup)
        results.append({"name": name, "subtitle": subtitle, "lat": round(lat, 6), "lon": round(lon, 6)})

    # 1. Instant local matches from built-in Bengaluru landmarks
    ql = query.lower()
    for name, (lat, lon) in PLACES.items():
        if ql in name.lower():
            add_item(name, "Bengaluru landmark", lat, lon)

    # 2. Photon (fast OSM autocomplete) bounded to Bengaluru BBOX
    b = config.BBOX
    bbox_str = f"{b['west']},{b['south']},{b['east']},{b['north']}"
    try:
        r = requests.get(
            "https://photon.komoot.io/api/",
            params={"q": query, "bbox": bbox_str, "lat": 12.9716, "lon": 77.5946, "limit": limit},
            headers=_GEO_HEADERS,
            timeout=6,
        )
        if r.ok:
            for feat in r.json().get("features", []):
                lon, lat = feat["geometry"]["coordinates"]
                p = feat.get("properties", {})
                name = p.get("name") or p.get("street") or p.get("locality") or p.get("district")
                if not name:
                    continue
                parts = [p.get(k) for k in ("street", "locality", "district", "suburb", "city") if p.get(k) and p.get(k) != name]
                subtitle = ", ".join(dict.fromkeys(parts[:3])) or "Bengaluru"
                add_item(name, subtitle, float(lat), float(lon))
    except Exception:
        pass

    # 3. Nominatim fallback if Photon returned too few results
    if len(results) < 3:
        try:
            r = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={
                    "q": f"{query}, Bengaluru",
                    "format": "jsonv2",
                    "bounded": 1,
                    "viewbox": f"{b['west']},{b['north']},{b['east']},{b['south']}",
                    "limit": limit,
                },
                headers=_GEO_HEADERS,
                timeout=6,
            )
            if r.ok:
                for item in r.json():
                    lat, lon = float(item["lat"]), float(item["lon"])
                    disp = item.get("display_name", "")
                    parts = [s.strip() for s in disp.split(",") if s.strip()]
                    name = item.get("name") or (parts[0] if parts else query)
                    subtitle = ", ".join(parts[1:4]) if len(parts) > 1 else "Bengaluru"
                    add_item(name, subtitle, lat, lon)
        except Exception:
            pass

    out = results[:limit]
    if len(_geo_cache) > 500:
        _geo_cache.clear()
    _geo_cache[key] = out
    return {"results": out}


@app.get("/api/reverse")
def reverse_geocode(lat: float, lon: float):
    """Turn GPS [lat, lon] into a readable Bengaluru street/area name."""
    # NaN/inf pass FastAPI's float parsing but cannot go back out as JSON, so they used to end in a 500.
    if not (np.isfinite(lat) and np.isfinite(lon)):
        raise HTTPException(400, "lat and lon must be real numbers")
    if not _in_bbox(lat, lon):
        return {"name": "Outside Bengaluru", "subtitle": f"{lat:.4f}, {lon:.4f}", "lat": lat, "lon": lon}
    try:
        r = requests.get(
            "https://photon.komoot.io/reverse",
            params={"lat": lat, "lon": lon},
            headers=_GEO_HEADERS,
            timeout=5,
        )
        if r.ok:
            feats = r.json().get("features", [])
            if feats:
                p = feats[0].get("properties", {})
                name = p.get("name") or p.get("street") or p.get("locality") or p.get("district") or "My Location"
                parts = [p.get(k) for k in ("locality", "district", "suburb") if p.get(k) and p.get(k) != name]
                return {"name": name, "subtitle": ", ".join(dict.fromkeys(parts[:2])) or "Bengaluru", "lat": lat, "lon": lon}
    except Exception:
        pass
    return {"name": "My Location", "subtitle": f"{lat:.4f}, {lon:.4f}", "lat": lat, "lon": lon}


def bias_factor():
    f = config.OUT_DIR / "backtest_rain_bias.csv"
    return round(float(pd.read_csv(f).ratio.median()), 1) if f.exists() else 1.0


# The last successful forecasts are kept on disk (cache/ is git-ignored), so a demo still works when
# Open-Meteo is down or the venue has no internet: the dashboard then shows the older fetch time.
FORECAST_CACHE = config.ROOT / "cache" / "forecast_outlook.pkl"
LIVE_HOURLY_CACHE = config.ROOT / "cache" / "live_hourly.csv"


def fetched_label(ts):
    """HH:MM for a forecast fetched today, '15 Dec 18:05' for an older saved one."""
    lt = time.localtime(ts)
    return time.strftime("%H:%M" if time.strftime("%Y%m%d", lt) == time.strftime("%Y%m%d") else "%d %b %H:%M", lt)


def live_forecast():
    if _forecast["data"] is None or time.time() - _forecast["at"] > FORECAST_TTL_S:
        try:
            _forecast["data"] = rainfeed.forecast_outlook(pd.read_csv(config.HOTSPOTS_CSV), days=1 + len(OUTLOOK_DAYS))
            _forecast["at"] = time.time()
            try:
                FORECAST_CACHE.parent.mkdir(exist_ok=True)
                pd.to_pickle({"data": _forecast["data"], "at": _forecast["at"]}, FORECAST_CACHE)
            except OSError:
                pass
        except Exception:
            mlops_metrics.UPSTREAM_ERRORS.labels(upstream="open_meteo").inc()
            if _forecast["data"] is not None:
                return _forecast["data"], _forecast["at"]
            if FORECAST_CACHE.exists():
                saved = pd.read_pickle(FORECAST_CACHE)
                _forecast.update(data=saved["data"], at=saved["at"])
                return _forecast["data"], _forecast["at"]
            raise
    return _forecast["data"], _forecast["at"]


# ---------------- live ML model (combined_models/live_model.py) ----------------
LIVE_DIR = config.ROOT / "combined_models" / "models"
LIVE_URL = "https://api.open-meteo.com/v1/forecast"
LIVE_DAYS = 4                                   # today + 3 days ahead
DAY_LABELS = ["Today", "Tomorrow", "In 2 days", "In 3 days"]
ML_STATUS = {"high": "red", "medium": "amber", "low": "green"}
_live = {"at": 0.0, "rows": None}


def live_model():
    if "bst" not in _live:
        model_path = LIVE_DIR / "live_model.txt"
        if not model_path.exists():
            raise HTTPException(404, "live model not found; run combined_models/live_model.py")
        # Normalize CRLF -> LF because Git on Windows can convert line endings and break LightGBM's parser.
        model_str = model_path.read_text(encoding="utf-8").replace("\r\n", "\n")
        _live["bst"] = lgb.Booster(model_str=model_str)
        _live["meta"] = json.loads((LIVE_DIR / "live_model.json").read_text(encoding="utf-8"))
        _live["static"] = pd.read_csv(LIVE_DIR / "live_ward_static.csv")
    return _live["bst"], _live["meta"], _live["static"]


def live_hourly(cells):
    """Hourly rain and soil moisture per 0.1 degree cell: the last 31 days and the next 4 (Open-Meteo)."""
    params = {"latitude": ",".join(c.split("_")[0] for c in cells), "longitude": ",".join(c.split("_")[1] for c in cells),
              "hourly": "precipitation,soil_moisture_0_to_7cm", "past_days": live_features.HISTORY_DAYS,
              "forecast_days": LIVE_DAYS, "timezone": "Asia/Kolkata"}
    try:
        r = requests.get(LIVE_URL, params=params, timeout=30)
        r.raise_for_status()
        data = r.json()
        hourly = pd.concat(pd.DataFrame({"time": loc["hourly"]["time"], "cell": c, "mm": loc["hourly"]["precipitation"],
                                         "sm": loc["hourly"]["soil_moisture_0_to_7cm"]})
                           for c, loc in zip(cells, data if isinstance(data, list) else [data]))
    except Exception:
        if not LIVE_HOURLY_CACHE.exists():
            raise
        _live["fetched_at"] = LIVE_HOURLY_CACHE.stat().st_mtime  # an older saved forecast
        return pd.read_csv(LIVE_HOURLY_CACHE)
    _live["fetched_at"] = time.time()
    try:
        LIVE_HOURLY_CACHE.parent.mkdir(exist_ok=True)
        hourly.to_csv(LIVE_HOURLY_CACHE, index=False)
    except OSError:
        pass
    return hourly


def ml_live_rows():
    """Every ward scored for today and the next 3 days. Refreshed with the forecast every 30 minutes."""
    if _live["rows"] is None or time.time() - _live["at"] > FORECAST_TTL_S:
        try:
            bst, meta, static = live_model()
            today = pd.Timestamp.now(tz="Asia/Kolkata").normalize().tz_localize(None)
            dates = [today + pd.Timedelta(days=k) for k in range(LIVE_DAYS)]
            hourly = live_hourly(sorted(static.cell.unique()))
            hourly = mlops_validation.validate_live_hourly(hourly)
            _, filled = live_features.fill_gaps(hourly)  # live_rows fills them; count them for the dashboard
            rows = live_features.live_rows(hourly, static, dates)
            if rows.empty:
                raise HTTPException(503, "ML forecast unavailable: the forecast came back incomplete")
            rows["prob"] = bst.predict(rows[live_features.FEATURES])
            _live["gaps_filled"] = filled
            lv = meta["risk_levels"]
            rows["level"] = live_features.risk_level(rows.prob.to_numpy(), lv["high"], lv["medium"], rows.rain_3d.to_numpy())
            rows = mlops_validation.validate_live_predictions(rows)
            rows["day"] = (rows.date - today).dt.days
            today_df = rows[rows["day"] == 0]
            mlops_metrics.update_ml_ward_gauges(
                high=int((today_df["level"] == "high").sum()),
                medium=int((today_df["level"] == "medium").sum()),
                low=int((today_df["level"] == "low").sum()),
            )
            _live.update(rows=rows, at=time.time())
        except Exception:
            if _live["rows"] is not None:
                return _live["rows"], _live.get("fetched_at", _live["at"])
            raise
    return _live["rows"], _live.get("fetched_at", _live["at"])


def hotspot_wards():
    """Which BBMP ward each dashboard hotspot sits in (None if outside the 198 wards)."""
    if "hs_ward" not in _live:
        from pipeline import labels
        hs = pd.read_csv(config.HOTSPOTS_CSV)
        pts = gpd.GeoDataFrame(hs[["id"]], geometry=gpd.points_from_xy(hs.lon, hs.lat), crs="EPSG:4326")
        j = gpd.sjoin(pts, labels.wards()[["ward", "geometry"]].to_crs("EPSG:4326"), predicate="within", how="left")
        _live["hs_ward"] = {i: (w if isinstance(w, str) else None) for i, w in zip(j.id, j.ward)}
    return _live["hs_ward"]


def street_risk():
    """Stage 1 flood-prone street spots, matched to the router's road segments once."""
    if "street" not in _live:
        from pipeline.street_risk import StreetRisk
        _live["street"] = StreetRisk(router.edges)
    return _live["street"]


def ml_day_levels(q):
    """Ward levels for the day the route is planned on. Returns ({day: {ward: (level, prob)}}, the day,
    the base rate for "x times a typical day", and a description of the source)."""
    if q.mode == "replay":  # leak-free Model E on a past test day (recorded rain)
        days, dates = ml_tables()
        date = q.ml_date or DEFAULT_REPLAY_DAY
        d = days[days.date == date]
        if d.empty:
            raise HTTPException(404, f"no ML predictions for {date}; test days run {dates['min']} to {dates['max']}")
        by_day = {0: {w: (ml_level(p), float(p)) for w, p in zip(d.ward, d.prob)}}
        return by_day, 0, float(days.prob.mean()), {"source": "replay", "date": date,
                                                     "model": "leak-free Stage 2 (replay, recorded rain)"}
    try:  # live model on the Open-Meteo forecast
        rows, fetched = ml_live_rows()
    except HTTPException:
        raise
    except Exception as e:  # keep the demo alive without network
        raise HTTPException(503, f"ML forecast unavailable: {e.__class__.__name__}")
    by_day = {}
    for r in rows.itertuples():
        by_day.setdefault(int(r.day), {})[r.ward] = (r.level, float(r.prob))
    day = min(max(q.ml_day, 0), max(by_day))
    _, meta, _ = live_model()
    date = rows[rows.day == day].date.iloc[0].strftime("%Y-%m-%d")
    return by_day, day, meta["n_train_positive"] / meta["n_train_rows"], {
        "source": "live", "day": day, "label": DAY_LABELS[day], "date": date, "model": "live forecast model",
        "fetched_at": fetched_label(fetched), "gaps_filled": _live.get("gaps_filled", 0)}


MAX_SNAP_M = 1500  # a point farther than this from the road graph gets no honest route time
MAX_BLOCKAGE = 0.95  # a drain 100% blocked has a flood threshold of 0, i.e. rain / 0: treat as 95%


class Query(BaseModel):
    mode: Literal["scenario", "live", "replay"] = "scenario"  # replay = a past test day, ML
    risk_source: Literal["physics", "ml"] = "physics"         # live mode only
    ml_day: int = Field(0, ge=0, le=3)                         # live ML: 0 = today .. 3 days ahead
    ml_date: Optional[str] = Field(None, max_length=10)        # replay: YYYY-MM-DD, Jan 2024 - Jun 2025
    demand: int = Field(2500, ge=0, le=10000)                  # drivers per hour making this trip
    traffic_period: Literal["current", "off_peak", "morning_peak", "evening_peak"] = "current"
    traffic_level: Literal["light", "typical", "heavy"] = "typical"
    max_routes: int = Field(3, ge=1, le=3)
    max_route_share: float = Field(0.8, ge=0.5, le=1.0)
    rain_today: float = Field(30, ge=0, le=300)                # mm/h
    rain_later: float = Field(0, ge=0, le=300)
    later_day: int = Field(2, ge=1, le=3)
    correct_bias: bool = True
    blockage: float = Field(0.2, ge=0, le=1)
    culvert: Optional[str] = None
    culvert_blockage: float = Field(0.9, ge=0, le=1)
    origin: str = "Koramangala (Forum)"
    dest: str = "Marathahalli"
    origin_coords: Optional[Tuple[float, float]] = None        # optional [lat, lon] for mobile GPS
    dest_coords: Optional[Tuple[float, float]] = None          # optional [lat, lon] for custom destination

    @field_validator("blockage", "culvert_blockage")
    @classmethod
    def cap_blockage(cls, v):
        return min(v, MAX_BLOCKAGE)


@app.get("/api/meta")
def meta():
    hs = pd.read_csv(config.HOTSPOTS_CSV)
    return {
        "hotspots": hs[["id", "name", "lat", "lon", "kind"]].to_dict("records"),
        "places": [{"name": k, "lat": v[0], "lon": v[1]} for k, v in PLACES.items()],
        "culverts": [{"id": k, "label": v[2]} for k, v in culverts.items()],
        "bias_factor": bias_factor(),
        "replay": replay_dates(),
    }


def replay_dates():
    try:
        return ml_tables()[1]
    except HTTPException:
        return None  # no ML outputs on this machine: the "Past storm" mode stays unavailable


@app.get("/api/drains")
def drains():
    return drain_graph.edges_geojson()


def _resolve_point(name: str, coords: Optional[Tuple[float, float]], label: str) -> Tuple[float, float]:
    if coords is not None:
        lat, lon = float(coords[0]), float(coords[1])
        b = config.BBOX
        if not (b["south"] <= lat <= b["north"] and b["west"] <= lon <= b["east"]):
            raise HTTPException(400, f"{label} coordinates are outside Bengaluru coverage area")
        return (lat, lon)
    if name not in PLACES:
        raise HTTPException(400, f"unknown {label} place")
    return PLACES[name]


@app.post("/api/assess")
def assess(q: Query):
    origin_pt = _resolve_point(q.origin, q.origin_coords, "origin")
    dest_pt = _resolve_point(q.dest, q.dest_coords, "destination")
    if abs(origin_pt[0] - dest_pt[0]) < 1e-4 and abs(origin_pt[1] - dest_pt[1]) < 1e-4:
        raise HTTPException(400, "start and destination are the same: pick a different destination")
    for label, pt in (("start", origin_pt), ("destination", dest_pt)):
        if router.snap_distance_m(*pt) > MAX_SNAP_M:
            raise HTTPException(400, f"{label} is too far from any mapped road ({MAX_SNAP_M / 1000:.1f} km): pick a point on or near a road")
    blockage = {"default": q.blockage}
    blocked = None
    if q.culvert:
        if q.culvert not in culverts:
            raise HTTPException(400, "unknown culvert")
        u, v, _ = culverts[q.culvert]
        blockage[(u, v)] = q.culvert_blockage
        blocked = model.segment_lonlat((u, v))

    forecast_info = None
    if q.mode == "live":
        factor = bias_factor() if q.correct_bias else 1.0
        try:
            fc, fetched = live_forecast()
        except Exception as e:  # keep the demo alive without network
            raise HTTPException(503, f"forecast unavailable: {e.__class__.__name__}")
        rain = {h: v[0][0] * factor for h, v in fc.items()}
        outlook = {k: {h: v[k][0] * factor for h, v in fc.items()} for k in OUTLOOK_DAYS}
        peak = max(fc, key=lambda h: fc[h][0][0])
        forecast_info = {
            "factor": factor, "fetched_at": fetched_label(fetched),
            "peak_raw_mm_h": fc[peak][0][0], "peak_hotspot": model.names[peak],
            "peak_time": fc[peak][0][1].strftime("%a %H:%M") if fc[peak][0][0] > 0 else None,
            "daily_peaks": [{"day": k, "max_mm_h": round(max(v[k][0] for v in fc.values()) * factor, 1)}
                            for k in range(1 + len(OUTLOOK_DAYS))],
        }
    elif q.mode == "replay":
        rain, outlook = 0.0, {}  # the ML model sets every level; physics is not used on replay days
    else:
        rain = q.rain_today
        outlook = {q.later_day: q.rain_later} if q.rain_later > 0 else {}

    a = model.assess(rain, blockage)
    watch = model.watch_days(outlook, blockage)

    # ML mode (live forecast with "ML model", or a replay day): each hotspot takes its ward's level for the
    # chosen day (High = red, Medium = amber); "watch" = its ward is High on a later forecast day. On top of
    # the hotspots, the Stage 1 flood-prone streets in High wards are closed and in Medium wards slowed.
    ml, ml_info, street, spots = {}, None, None, []
    if q.mode == "replay" or (q.mode == "live" and q.risk_source == "ml"):
        by_day, day, base_rate, ml_info = ml_day_levels(q)
        today = by_day[day]
        for hid, ward in hotspot_wards().items():
            if ward and ward in today:
                level, prob = today[ward]
                ml[hid] = {"ward": ward, "level": level, "prob": round(prob, 4), "times_usual": round(prob / base_rate, 1)}
                watch[hid] = [k - day for k in sorted(by_day) if k > day and by_day[k].get(ward, ("low",))[0] == "high"]
        a = a.copy()
        a["status"] = [ML_STATUS[ml[h]["level"]] if h in ml else str(s) for h, s in zip(a.id, a.status)]
        sr = street_risk()
        b, s, spots = sr.for_levels({w: lv for w, (lv, _) in today.items()})
        street = {"blocked": b, "slow": s, "edge_ward": sr.edge_ward}
        ml_info |= {"hotspots_in_wards": len(ml), "hotspots_total": len(a),
                    "high_wards": sum(lv == "high" for lv, _ in today.values()),
                    "medium_wards": sum(lv == "medium" for lv, _ in today.values()),
                    "street_spots_red": sum(p["status"] == "red" for p in spots),
                    "street_spots_amber": sum(p["status"] == "amber" for p in spots)}

    # For replay / future forecast days, evaluate at representative evening commute hour (18:00)
    # rather than whatever late-night clock the server happens to be running at.
    period_hours = {"off_peak": 14, "morning_peak": 8, "evening_peak": 18}
    default_hour = 18 if (q.mode == "replay" or (q.mode == "live" and q.ml_day > 0)) else travel_time.now_hour()
    eta_hour = period_hours.get(q.traffic_period, default_hour)
    rain_avg = (
        float(np.mean(list(rain.values()))) if isinstance(rain, dict) and rain
        else (25.0 if q.mode == "replay" else float(rain or 0.0))
    )
    live_t = live_traffic.live_edge_times(hour=eta_hour, rain_mm_h=rain_avg)
    res = router.route(
        origin_pt, dest_pt, a, street, hour=eta_hour, rain_mm_h=rain_avg, max_options=q.max_routes,
        live_times=live_t,
    )
    if res["usual"] is None and not res["options"]:
        raise HTTPException(404, "no drivable route between these two points")
    if res["usual"] is not None and res["usual"]["km"] < 0.05:
        raise HTTPException(400, "start and destination are on the same road point: pick a different destination")
    cf = model.clear_first(blockage, top=6)

    def finite(x, cap=999.0):  # JSON has no inf/NaN; a threshold of ~0 must not break the response
        return round(float(np.clip(np.nan_to_num(x, nan=0.0, posinf=cap), -cap, cap)), 2)

    hotspots = [{
        "id": h.id, "name": h.name, "lat": h.lat, "lon": h.lon, "kind": h.kind,
        "status": str(h.status) if str(h.status) in ("red", "amber", "green") else "red",
        "rain": finite(h.rain_mm_h), "threshold": finite(h.i_crit_mm_h), "ratio": finite(h.load_ratio),
        "bottleneck": h.bottleneck_label, "capacity_source": h.capacity_source, "watch": watch[h.id],
        "ml": ml.get(h.id),
    } for h in a.itertuples()]
    order = (lambda h: -(h["ml"]["prob"] if h["ml"] else -1)) if ml else (lambda h: -h["ratio"])

    def route_json(r):
        return None if r is None else {
            "latlon": r["latlon"],
            "km": round(r["km"], 1),
            "min": round(r["min"]),  # typical traffic for this hour (pipeline/travel_time.py)
            "min_free": round(r["min_free"], 1),
            "min_low": round(r["min_low"]),
            "min_high": max(round(r["min_high"]), round(r["min_low"]) + 1),
            "fuel_l": r.get("fuel_l"),
            "fuel_inr": r.get("fuel_inr"),
            "crosses": r["crosses"],
            "fallback": r.get("fallback", False),
            "extended_detour": r.get("extended_detour", False),
            "unsafe": bool(r.get("unsafe", False)),
            "edges": [[int(e[0]), int(e[1]), int(e[2])] for e in r.get("edges", [])],
        }

    # Spread drivers over safe options using realistic per-edge baseline times (Wardrop equilibrium, no double-counting)
    options, split = [], None
    if res["options"]:
        demand = q.demand
        slow_e = res.get("slow_edges", frozenset())
        blocked_e = res.get("blocked_edges", frozenset())
        all_edges = {e for o in res["options"] for e in o["edges"]}
        edge_t0 = {
            e: travel_time.edge_seconds(
                router.g.edges[e],
                res["eta_hour"],
                rain_mm_h=res["rain_mm_h"],
                is_slow=(e in slow_e),
                is_heavy=(e in blocked_e),
                live_s=live_t.get(e),
            )
            for e in all_edges
        }
        congestion_scale = {"light": 0.5, "typical": 1.0, "heavy": 1.5}[q.traffic_level]
        shares, minutes, all_first = traffic.split(
            router.g, [o["edges"] for o in res["options"]], demand,
            edge_t0=edge_t0, congestion_scale=congestion_scale,
            max_route_share=q.max_route_share,
        )
        vehicle_counts = traffic.allocate_vehicles(demand, shares)
        congestion_ratios = traffic.route_vc(
            router.g, [o["edges"] for o in res["options"]], vehicle_counts
        )
        options = []
        for i, (o, m, vehicles, vc) in enumerate(
            zip(res["options"], minutes, vehicle_counts, congestion_ratios)
        ):
            rj = route_json(o)
            m_val = round(float(m), 1)
            # The card shows min_split, so keep min on the same number: min, min_low and min_high
            # must agree, or an option can read "68 min · usually 57-79 min".
            rj["min"] = round(m_val)
            rj["min_low"] = round(m_val * travel_time.RANGE_LOW)
            rj["min_high"] = max(round(m_val * travel_time.RANGE_HIGH), rj["min_low"] + 1)
            options.append(rj | {
                "label": "ABC"[i],
                "share": round(vehicles / demand, 4) if demand else 0.0,
                "vehicles_per_hour": int(vehicles),
                "traffic_vc": round(float(vc), 3),
                "congestion_index": round(float(vc) * congestion_scale, 3),
                "traffic_status": traffic.congestion_status(float(vc) * congestion_scale),
                "min_split": m_val,
            })
        used = [o for o in options if o["vehicles_per_hour"] > 0]
        used_for_eta = used or options[:1]
        split = {"demand": demand, "min_all_first": round(float(all_first), 1),
                 "min_split": round(max(o["min_split"] for o in used_for_eta), 1), "routes_used": len(used),
                 "traffic_period": q.traffic_period, "hour": eta_hour,
                 "traffic_level": q.traffic_level, "max_routes": q.max_routes,
                 "max_route_share": q.max_route_share}

    unsafe_options = [
        route_json(route)
        | {
            "label": f"unsafe-{index + 1}",
            "share": 0.0,
            "vehicles_per_hour": 0,
            "min_split": round(float(route["min"]), 1),
        }
        for index, route in enumerate(res.get("unsafe_options", []))
    ]
    zones = json.loads(res["zones"].to_crs("EPSG:4326").to_json()) if res["zones"] is not None else None
    usual_crosses_waterlogging = bool(
        res["usual"]
        and any("(red)" in crossing.lower() or "(amber)" in crossing.lower() for crossing in res["usual"]["crosses"])
    )
    return {
        "hotspots": sorted(hotspots, key=order),
        "counts": {s: sum(h["status"] == s for h in hotspots) for s in ("red", "amber", "green")},
        "watch_count": sum(bool(h["watch"]) for h in hotspots),
        "rule_alerts": int(sum(rule_baseline(h["rain"]) for h in hotspots)),
        "route": {"usual": None if usual_crosses_waterlogging else route_json(res["usual"]),
                  "usual_crosses_waterlogging": usual_crosses_waterlogging,
                  "safe": route_json(res["safe"]), "options": options, "unsafe_options": unsafe_options, "split": split,
                  "inside_red_zone": res["inside_red_zone"]},
        "zones": zones,
        "blocked_segment": blocked,
        "clear_first": [] if cf.empty else cf.drop(columns="segment").to_dict("records"),
        "forecast": forecast_info,
        "ml": ml_info,
        "street_spots": spots,
    }


@app.get("/api/assess", include_in_schema=False)
def assess_wrong_method():
    """POST only. Without this the catch-all static mount answers 404, which reads like a missing
    endpoint instead of the wrong method."""
    raise HTTPException(405, "use POST /api/assess", headers={"Allow": "POST"})


@app.get("/api/ml_live")
def ml_live():
    """Live ML forecast: every ward's flood-complaint risk for today and the next 3 days."""
    try:
        rows, fetched = ml_live_rows()
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(503, f"ML forecast unavailable: {e.__class__.__name__}")
    _, meta, _ = live_model()
    base_rate = meta["n_train_positive"] / meta["n_train_rows"]
    zones = rows.drop_duplicates("ward").set_index("ward").zone
    days = []
    for day, g in rows.groupby("day"):
        g = g.sort_values("prob", ascending=False)
        days.append({
            "day": int(day), "label": DAY_LABELS[int(day)], "date": g.date.iloc[0].strftime("%Y-%m-%d"),
            "summary": {"high_risk_wards": int((g.level == "high").sum()),
                        "medium_risk_wards": int((g.level == "medium").sum()),
                        "max_rain_mm": round(float(g.rain.max()), 1)},
            # The live model's probabilities run about half the 2024-25 complaint rate (complaints rose after
            # training), so the dashboard shows "x times a typical day" (same scale as training), not a %.
            "wards": [{"ward": r.ward, "zone": zones[r.ward], "prob_stage2": round(float(r.prob), 4),
                       "times_usual": round(float(r.prob) / base_rate, 1),
                       "risk_level": r.level, "rain_mm": round(float(r.rain), 1),
                       "rain_3d_mm": round(float(r.rain_3d), 1), "actual_complaint": None} for r in g.itertuples()],
        })
    skill = [{"lead": int(m["rain_source"].split()[-1]), "auc": m["auc"], "high_recall": m["high_recall"],
              "high_false_alarm": m["high_false_alarm"]}
             for m in meta["test_metrics"] if str(m.get("rain_source", "")).startswith("forecast")]
    return {"model": "Live LightGBM: forecast rain, season, ward terrain and ward flood history",
            "fetched_at": fetched_label(fetched),
            "gaps_filled": _live.get("gaps_filled", 0),
            "levels": meta["risk_levels"], "skill": skill, "days": days}


@app.get("/api/wards")
def wards_geojson():
    """Return 198 BBMP ward polygons as GeoJSON for the ML Replay layer."""
    global _wards_geojson
    if _wards_geojson is None:
        kml = config.ROOT / "data" / "opencity" / "wards_2015.kml"
        if not kml.exists():
            raise HTTPException(404, "wards_2015.kml not found")
        w = gpd.read_file(kml)[["Ward_Name", "Zone", "geometry"]].rename(
            columns={"Ward_Name": "ward", "Zone": "zone"}
        ).to_crs("EPSG:4326")
        w["geometry"] = w.geometry.simplify(0.0002, preserve_topology=True)
        _wards_geojson = json.loads(w.to_json())
    return _wards_geojson


ML_OUT = config.ROOT / "combined_models" / "outputs"
DEFAULT_REPLAY_DAY = "2025-05-19"
_ml = {}


def ml_tables():
    """Leak-free test predictions for every ward and test day (Jan 2024 - Jun 2025), loaded once."""
    if "days" not in _ml:
        all_csv, may_csv = ML_OUT / "ml_replay_test_days.csv", ML_OUT / "ml_replay_2025_05_19.csv"
        if all_csv.exists():
            days = pd.read_csv(all_csv)
        elif may_csv.exists():  # older outputs: only the 19 May replay
            days = pd.read_csv(may_csv).rename(columns={"prob_stage2": "prob"}).assign(date=DEFAULT_REPLAY_DAY)
        else:
            raise HTTPException(404, "ML replay output not found; run combined_models/exp_baselines_leakfree.py")
        zones = gpd.read_file(config.ROOT / "data" / "opencity" / "wards_2015.kml")[["Ward_Name", "Zone"]]
        days["zone"] = days.ward.map(dict(zip(zones.Ward_Name, zones.Zone)))
        per_day = days.groupby("date").y.sum()
        scores = ML_OUT / "baselines_and_leakfree.csv"
        test = pd.read_csv(scores) if scores.exists() else pd.DataFrame(columns=["model", "auc", "within_day_auc"])
        test = test[test.model.str.contains("leak-free", na=False)]
        _ml["days"] = days
        _ml["dates"] = {
            "min": days.date.min(), "max": days.date.max(), "n_days": int(days.date.nunique()),
            "test_auc": float(test.auc.iloc[0]) if len(test) else None,
            "test_within_day_auc": float(test.within_day_auc.iloc[0]) if len(test) else None,
            # the days with the most wards reporting flooding, for quick jumps in the date picker
            "flood_days": [{"date": d, "wards_reported": int(n)} for d, n in per_day.nlargest(8).items()],
        }
    return _ml["days"], _ml["dates"]


def ml_level(p):
    return "high" if p >= 0.15 else ("medium" if p >= 0.05 else "low")


@app.get("/api/ml_replay")
def ml_replay(date: str = DEFAULT_REPLAY_DAY):
    """Leak-free Stage 2 LightGBM ward predictions for one test day (?date=YYYY-MM-DD, default 19 May 2025)."""
    days, dates = ml_tables()
    df = days[days.date == date].sort_values("prob", ascending=False)
    if df.empty:
        raise HTTPException(404, f"no ML predictions for {date}; test days run {dates['min']} to {dates['max']}")
    node_metrics_path = ML_OUT / "node_level_metrics.json"
    node_metrics = json.loads(node_metrics_path.read_text()) if node_metrics_path.exists() else {}

    wards = [{
        "ward": r.ward,
        "zone": r.zone,
        "prob_stage2": round(float(r.prob), 4),
        "risk_level": ml_level(float(r.prob)),
        "rain_mm": round(float(r.rain), 1),
        "rain_3d_mm": round(float(r.rain_3d), 1),
        "actual_complaint": int(r.y),
    } for r in df.itertuples()]

    reported = int(df.y.sum())
    # How well the model ranked the wards on this one day (needs at least one ward with and without a report).
    day_auc = round(float(roc_auc_score(df.y, df.prob)), 3) if 0 < reported < len(df) else None
    return {
        "date": date,
        # Stage 1 scores are not inputs here: they did not improve the ward-day model (combined_models/README.md).
        "model": "Stage 2 LightGBM Model E (leak-free, 53 features)",
        "dates": dates,
        "summary": {
            "n_wards": len(wards),
            "high_risk_wards": sum(w["risk_level"] == "high" for w in wards),
            "medium_risk_wards": sum(w["risk_level"] == "medium" for w in wards),
            "actual_flood_wards": reported,
            "high_wards_reported": sum(w["risk_level"] == "high" and w["actual_complaint"] for w in wards),
            "day_auc": day_auc,
            "city_street_day_auc_combined": round(node_metrics.get("city_street_day_auc_combined", 0.0), 3),
        },
        "wards": wards,
    }


# ---------------- live GPS traffic & step-by-step dynamic rerouting ----------------


class TelemetryPing(BaseModel):
    session_id: str = Field(..., min_length=4, max_length=64)
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    speed_mps: Optional[float] = Field(None, ge=0.0, le=50.0)
    heading_deg: Optional[float] = Field(None, ge=0.0, le=360.0)
    accuracy_m: Optional[float] = Field(None, ge=0.0, le=500.0)
    ts: Optional[float] = None


class SimRequest(BaseModel):
    action: Literal["start", "stop", "inject_preset", "inject_route", "clear"]
    n_vehicles: int = Field(80, ge=10, le=250)
    preset: Optional[str] = None
    edges: Optional[list[list[int]]] = None
    speed_kmh: float = Field(5.5, ge=2.0, le=40.0)
    label: str = "Live Jam Ahead"


class NavStepRequest(BaseModel):
    session_id: str = Field(..., min_length=4, max_length=64)
    lat: float = Field(..., ge=-90.0, le=90.0)
    lon: float = Field(..., ge=-180.0, le=180.0)
    speed_mps: Optional[float] = Field(None, ge=0.0, le=50.0)
    heading_deg: Optional[float] = Field(None, ge=0.0, le=360.0)
    accuracy_m: Optional[float] = Field(None, ge=0.0, le=500.0)
    dest_coords: Tuple[float, float]
    active_route_edges: list[list[int]] = Field(default_factory=list)
    mode: Literal["scenario", "live", "replay"] = "live"
    risk_source: Literal["physics", "ml"] = "ml"
    ml_day: int = Field(0, ge=0, le=3)
    ml_date: str = DEFAULT_REPLAY_DAY
    rain_today: float = Field(0.0, ge=0.0, le=150.0)
    blockage: float = Field(0.2, ge=0.0, le=0.95)
    last_reroute_ts: float = 0.0
    source: Literal["real", "sim"] = "real"


@app.post("/api/telemetry/ping")
def telemetry_ping(p: TelemetryPing):
    """Ingest one anonymous GPS probe ping into the live traffic engine."""
    if not _in_bbox(p.lat, p.lon):
        return {"matched": False, "edge": None, "reason": "outside_bengaluru"}
    return live_traffic.ingest_ping(
        session_id=p.session_id,
        lat=p.lat,
        lon=p.lon,
        speed_mps=p.speed_mps,
        heading_deg=p.heading_deg,
        accuracy_m=p.accuracy_m,
        ts=p.ts,
        source="real",
    )


@app.get("/api/traffic/live")
def traffic_live():
    """Live congested road segments + vehicle telemetry counts + simulator status."""
    snap = live_traffic.snapshot_for_map()
    mlops_metrics.update_traffic_gauges(
        real_vehicles=snap.get("real_vehicles", 0),
        sim_vehicles=snap.get("sim_vehicles", 0),
        congested_edges=snap.get("congested_edges", 0),
    )
    snap["simulator"] = traffic_sim.status()
    snap["show_simulate_drive"] = SHOW_SIMULATE_DRIVE
    return snap


# On a hosted server anyone could otherwise start the simulator or fake a jam in the middle of a demo.
# Set WL_DEMO_KEY there; requests must then carry it in X-Demo-Key (the app sends the key typed in
# Settings). Unset (a laptop on the presenter's own hotspot), the controls stay open.
DEMO_KEY = os.environ.get("WL_DEMO_KEY", "").strip()


@app.post("/api/traffic/sim")
def traffic_sim_control(req: SimRequest, x_demo_key: Optional[str] = Header(None)):
    """Control the optional off-by-default Bengaluru fleet & jam simulator (for demos/testing)."""
    if DEMO_KEY and (x_demo_key or "").strip() != DEMO_KEY:
        raise HTTPException(403, "Demo controls are locked on this server: enter the demo key in Settings")
    if req.action == "start":
        return traffic_sim.start(n_vehicles=req.n_vehicles)
    if req.action == "stop":
        return traffic_sim.stop()
    if req.action == "clear":
        return traffic_sim.clear_jams()
    if req.action == "inject_preset":
        if not req.preset:
            raise HTTPException(400, "preset is required")
        try:
            return traffic_sim.inject_preset_jam(req.preset)
        except ValueError as e:
            raise HTTPException(400, str(e))
    if req.action == "inject_route":
        if not req.edges:
            raise HTTPException(400, "edges list is required")
        return traffic_sim.inject_route_jam(
            [tuple(e) for e in req.edges], speed_kmh=req.speed_kmh, label=req.label
        )
    raise HTTPException(400, "unknown action")


@app.post("/api/navigation/step")
def navigation_step(req: NavStepRequest):
    """Step-by-step rolling-horizon rerouter for active GO navigation.
    Feeds the driver's own GPS ping into live traffic, re-evaluates remaining live ETA,
    and searches branch-ahead alternative routes (>= 150m ahead) with Switch/Keep hysteresis."""
    if not _in_bbox(req.lat, req.lon) or not _in_bbox(req.dest_coords[0], req.dest_coords[1]):
        raise HTTPException(400, "coordinates are outside Bengaluru coverage area")

    # 1. Close the loop: active navigator contributes its own GPS probe to live traffic
    probe = live_traffic.ingest_ping(
        session_id=req.session_id,
        lat=req.lat,
        lon=req.lon,
        speed_mps=req.speed_mps,
        heading_deg=req.heading_deg,
        accuracy_m=req.accuracy_m,
        source=req.source,
    )

    # 2. Resolve current flood state (lightweight reuse of existing assessment logic)
    blockage = {"default": req.blockage}
    if req.mode == "replay":
        rain = 0.0
    elif req.mode == "live":
        try:
            fc, _ = live_forecast()
            rain = {hid: float(d[0][0]) for hid, d in fc.items()}
        except Exception:
            rain = 0.0
    else:
        rain = req.rain_today
    a = model.assess(rain, blockage)
    street = None
    if req.mode == "replay" or (req.mode == "live" and req.risk_source == "ml"):
        try:
            q_stub = Query(
                mode=req.mode, risk_source=req.risk_source, ml_day=req.ml_day, ml_date=req.ml_date
            )
            by_day, day, _, _ = ml_day_levels(q_stub)
            today = by_day[day]
            a = a.copy()
            hw = hotspot_wards()
            a["status"] = [
                ML_STATUS[today[hw[h]][0]] if (h in hw and hw[h] in today) else str(s)
                for h, s in zip(a.id, a.status)
            ]
            sr = street_risk()
            b, s, _ = sr.for_levels({w: lv for w, (lv, _) in today.items()})
            street = {"blocked": b, "slow": s, "edge_ward": sr.edge_ward}
        except Exception:
            street = None

    eta_hour = 18 if (req.mode == "replay" or (req.mode == "live" and req.ml_day > 0)) else travel_time.now_hour()
    rain_avg = (
        float(np.mean(list(rain.values()))) if isinstance(rain, dict) and rain
        else (25.0 if req.mode == "replay" else float(rain or 0.0))
    )
    live_t = live_traffic.live_edge_times(hour=eta_hour, rain_mm_h=rain_avg)

    step = router.navigation_step(
        pos=(req.lat, req.lon),
        dest=req.dest_coords,
        active_edges=req.active_route_edges,
        assessed=a,
        street=street,
        hour=eta_hour,
        rain_mm_h=rain_avg,
        live_times=live_t,
        last_reroute_ts=req.last_reroute_ts,
    )
    step["probe"] = probe
    if step.get("status") == "rerouted_off_route":
        mlops_metrics.REROUTES_TOTAL.labels(reason="off_route").inc()
    elif step.get("recommended_switch"):
        reason = "flood" if step["recommended_switch"].get("avoids_flood") else "jam"
        mlops_metrics.REROUTES_TOTAL.labels(reason=reason).inc()
    return step


@app.get("/")
def index():
    idx = UNIFIED_WEB / "index.html"
    if idx.exists():
        return FileResponse(idx)
    return JSONResponse(
        {"service": "waterlogging-engine", "message": "Web UI not built yet. Run: cd mobile && npm run export:web"}
    )


if UNIFIED_WEB.exists():
    app.mount("/", StaticFiles(directory=UNIFIED_WEB), name="web")

def _lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def warmup():
    """Pre-load ML models, tables, and Stage 1 street risk at boot so the first mobile request is fast."""
    global _WARMED_UP
    if _WARMED_UP:
        return
    t0 = time.time()
    for name, fn in [
        ("live_model", live_model),
        ("ml_tables", ml_tables),
        ("hotspot_wards", hotspot_wards),
        ("street_risk", street_risk),
    ]:
        try:
            fn()
        except Exception as e:
            print(f"[warmup] skipped {name}: {e}", flush=True)
    _WARMED_UP = True
    print(f"[warmup] ready in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    lan = _lan_ip()
    print(f"\n  Web dashboard     : http://localhost:{port}", flush=True)
    print(f"  Mobile (Expo Go)  : http://{lan}:{port}\n", flush=True)
    uvicorn.run(app, host=host, port=port)
