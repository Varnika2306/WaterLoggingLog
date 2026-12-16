"""MLOps tooling for Bengaluru Waterlogging Early-Warning:
- metrics.py      : Prometheus telemetry (API latency, live traffic, reroutes, ML ward risk)
- validation.py   : Pandera schema validation for live Open-Meteo weather & ML predictions
- drift_report.py : Evidently AI data & prediction drift report generator
- track_stage2.py : MLflow experiment logging & Champion/Challenger model registry
"""
