"""Prometheus telemetry metrics for server.py (API latency, live traffic, reroutes, ML risk)."""
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

HTTP_REQUESTS = Counter(
    "wl_http_requests_total",
    "Total HTTP API requests",
    ["method", "endpoint", "status"],
)

HTTP_DURATION = Histogram(
    "wl_http_request_duration_seconds",
    "HTTP API request latency in seconds",
    ["endpoint"],
    buckets=(0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
)

LIVE_ACTIVE_VEHICLES = Gauge(
    "wl_live_active_vehicles",
    "Active vehicles tracked in live GPS traffic engine",
    ["source"],  # real | sim
)

LIVE_CONGESTED_EDGES = Gauge(
    "wl_live_congested_edges",
    "Road segments currently congested (ratio >= 1.25)",
)

REROUTES_TOTAL = Counter(
    "wl_reroutes_total",
    "Dynamic mid-trip reroute suggestions and off-route triggers",
    ["reason"],  # jam | flood | off_route
)

ML_WARD_RISK_COUNT = Gauge(
    "wl_ml_ward_risk_count",
    "Number of Bengaluru wards at each ML flood risk level (Today)",
    ["level"],  # high | medium | low
)

UPSTREAM_ERRORS = Counter(
    "wl_upstream_errors_total",
    "External API failures (Open-Meteo, Photon)",
    ["upstream"],  # open_meteo | photon
)

VALIDATION_FAILURES = Counter(
    "wl_validation_failures_total",
    "Pandera schema validation failures on live inputs or predictions",
    ["schema"],  # live_hourly | live_predictions
)

DRIFT_DETECTED = Gauge(
    "wl_ml_drift_detected",
    "1 if latest Evidently drift report detected dataset drift, else 0",
)

DRIFT_SHARE = Gauge(
    "wl_ml_drifted_columns_share",
    "Fraction of monitored features/predictions with statistically significant drift",
)


def observe_http(method: str, path: str, status_code: int, duration_s: float):
    # Collapse high-cardinality paths to clean route buckets
    endpoint = path if path.startswith("/api/") else "/static"
    HTTP_REQUESTS.labels(method=method, endpoint=endpoint, status=str(status_code)).inc()
    HTTP_DURATION.labels(endpoint=endpoint).observe(max(0.0, duration_s))


def update_traffic_gauges(real_vehicles: int, sim_vehicles: int, congested_edges: int):
    LIVE_ACTIVE_VEHICLES.labels(source="real").set(real_vehicles)
    LIVE_ACTIVE_VEHICLES.labels(source="sim").set(sim_vehicles)
    LIVE_CONGESTED_EDGES.set(congested_edges)


def update_ml_ward_gauges(high: int, medium: int, low: int):
    ML_WARD_RISK_COUNT.labels(level="high").set(high)
    ML_WARD_RISK_COUNT.labels(level="medium").set(medium)
    ML_WARD_RISK_COUNT.labels(level="low").set(low)


def render_metrics():
    return generate_latest(), CONTENT_TYPE_LATEST
