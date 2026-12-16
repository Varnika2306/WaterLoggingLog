"""Pandera schema validation for live Open-Meteo weather inputs & Stage 2 LightGBM predictions."""
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

from mlops.metrics import VALIDATION_FAILURES

LIVE_HOURLY_SCHEMA = DataFrameSchema(
    {
        "time": Column(object, nullable=False),
        "cell": Column(str, nullable=False),
        "mm": Column(float, Check.in_range(0.0, 350.0), nullable=True, coerce=True),
        "sm": Column(float, Check.in_range(0.0, 1.0), nullable=True, coerce=True),
    },
    strict=False,
)

LIVE_PREDICTIONS_SCHEMA = DataFrameSchema(
    {
        "ward": Column(str, nullable=False),
        "prob": Column(float, Check.in_range(0.0, 1.0), nullable=False, coerce=True),
        "level": Column(str, Check.isin(["low", "medium", "high"]), nullable=False),
    },
    strict=False,
)


def validate_live_hourly(df: pd.DataFrame) -> pd.DataFrame:
    """Validate Open-Meteo hourly precipitation & soil moisture before feature generation.
    On minor range anomalies (e.g. negative sensor glitch), records a Prometheus validation
    failure and sanitizes bounds so live routing stays available."""
    try:
        return LIVE_HOURLY_SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        VALIDATION_FAILURES.labels(schema="live_hourly").inc()
        print(f"[pandera] live_hourly validation warning: {len(exc.failure_cases)} issue(s), sanitizing", flush=True)
        clean = df.copy()
        if "mm" in clean.columns:
            clean["mm"] = pd.to_numeric(clean["mm"], errors="coerce").clip(lower=0.0, upper=350.0)
        if "sm" in clean.columns:
            clean["sm"] = pd.to_numeric(clean["sm"], errors="coerce").clip(lower=0.0, upper=1.0)
        return clean


def validate_live_predictions(df: pd.DataFrame) -> pd.DataFrame:
    """Validate Stage 2 LightGBM ward predictions before serving to map/routing."""
    try:
        return LIVE_PREDICTIONS_SCHEMA.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        VALIDATION_FAILURES.labels(schema="live_predictions").inc()
        print(f"[pandera] live_predictions validation warning: {len(exc.failure_cases)} issue(s)", flush=True)
        clean = df.copy()
        if "prob" in clean.columns:
            clean["prob"] = pd.to_numeric(clean["prob"], errors="coerce").fillna(0.0).clip(0.0, 1.0)
        return clean
