"""Evidently AI Data & Prediction Drift Monitor for Stage 2 LightGBM.

Compares current live weather + ward flood probability distributions against the
historical monsoon test reference set (`combined_models/outputs/ml_replay_test_days.csv`),
generating:
  - outputs/mlops/drift_report.html  (interactive visual report)
  - outputs/mlops/drift_summary.json (machine-readable summary for /api/mlops/drift & Prometheus)

CLI usage:
    .\\venv\\Scripts\\python.exe -m mlops.drift_report
"""
import json
from pathlib import Path
import time
from typing import Optional

import numpy as np
import pandas as pd

import config
from mlops.metrics import DRIFT_DETECTED, DRIFT_SHARE

REF_CSV = config.ROOT / "combined_models" / "outputs" / "ml_replay_test_days.csv"
OUT_DIR = config.OUT_DIR / "mlops"
SUMMARY_PATH = OUT_DIR / "drift_summary.json"
HTML_PATH = OUT_DIR / "drift_report.html"
MONITORED_COLS = ["rain", "rain_3d", "prob"]


def _load_reference() -> pd.DataFrame:
    if not REF_CSV.exists():
        raise FileNotFoundError(f"Reference replay table not found: {REF_CSV}")
    df = pd.read_csv(REF_CSV)
    cols = [c for c in MONITORED_COLS if c in df.columns]
    return df[cols].dropna().reset_index(drop=True)


def run_drift_check(
    current_df: pd.DataFrame,
    reference_df: Optional[pd.DataFrame] = None,
    out_dir: Path = OUT_DIR,
) -> dict:
    """Run Evidently DataDriftPreset on `current_df` vs `reference_df` and persist HTML + JSON."""
    ref = _load_reference() if reference_df is None else reference_df.copy()
    cur = current_df.copy()
    # Normalize live_rows column names to match reference replay columns
    if "rain_24h" in cur.columns and "rain" not in cur.columns:
        cur["rain"] = cur["rain_24h"]

    cols = [c for c in MONITORED_COLS if c in ref.columns and c in cur.columns]
    if not cols:
        raise ValueError(f"No overlapping monitored columns between ref={list(ref.columns)} and cur={list(cur.columns)}")

    ref_sub = ref[cols].dropna().reset_index(drop=True)
    cur_sub = cur[cols].dropna().reset_index(drop=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    html_path = out_dir / "drift_report.html"
    summary_path = out_dir / "drift_summary.json"

    drifted_cols = []
    dataset_drift = False
    share_drifted = 0.0
    evidently_version = "unknown"

    try:
        # Compatibility shim: pandas 3.x removed `infer_dtype_from_object` still imported by evidently.legacy
        import pandas.core.dtypes.common as _pd_common
        if not hasattr(_pd_common, "infer_dtype_from_object"):
            _pd_common.infer_dtype_from_object = lambda dtype: np.dtype(dtype)
        import evidently
        evidently_version = getattr(evidently, "__version__", "unknown")
        # Support both Evidently 0.7+ (evidently.presets) and 0.4-0.6 (evidently.metric_preset)
        try:
            from evidently import Report
            from evidently.presets import DataDriftPreset

            report = Report([DataDriftPreset()])
            snap = report.run(current_data=cur_sub, reference_data=ref_sub)
            snap.save_html(str(html_path))
            raw = snap.dict()
            for m in raw.get("metrics", []):
                val = m.get("value", {})
                if isinstance(val, dict) and "share" in val:
                    share_drifted = float(val.get("share", 0.0))
                    dataset_drift = share_drifted >= 0.5
                cfg = m.get("config", {})
                col = cfg.get("column")
                if col and isinstance(val, (int, float)):
                    # ValueDrift returns p-value or distance; threshold check via config
                    thresh = float(cfg.get("threshold", 0.05))
                    method = str(cfg.get("method", "")).lower()
                    is_p = "ks" in method or "chi" in method or "p_value" in method or thresh <= 0.1
                    if (is_p and val < thresh) or (not is_p and val > thresh):
                        drifted_cols.append(col)
        except ImportError:
            from evidently.metric_preset import DataDriftPreset
            from evidently.report import Report

            report = Report(metrics=[DataDriftPreset()])
            report.run(reference_data=ref_sub, current_data=cur_sub)
            report.save_html(str(html_path))
            raw = report.as_dict()
            for m in raw.get("metrics", []):
                res = m.get("result", {})
                if "dataset_drift" in res:
                    dataset_drift = bool(res["dataset_drift"])
                    share_drifted = float(res.get("share_of_drifted_columns", 0.0))
                if "drift_by_columns" in res:
                    drifted_cols = [
                        c for c, info in res["drift_by_columns"].items() if info.get("drift_detected")
                    ]
    except Exception as exc:
        # Lightweight KS fallback if Evidently is unavailable in a slim container
        from scipy.stats import ks_2samp

        for c in cols:
            _, pval = ks_2samp(ref_sub[c].to_numpy(), cur_sub[c].to_numpy())
            if pval < 0.05:
                drifted_cols.append(c)
        share_drifted = len(drifted_cols) / len(cols)
        dataset_drift = share_drifted >= 0.5
        evidently_version = f"ks-fallback ({exc.__class__.__name__})"

    DRIFT_DETECTED.set(1.0 if dataset_drift else 0.0)
    DRIFT_SHARE.set(round(share_drifted, 3))

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
        "evidently_version": evidently_version,
        "reference_rows": len(ref_sub),
        "current_rows": len(cur_sub),
        "monitored_columns": cols,
        "dataset_drift": dataset_drift,
        "share_drifted": round(share_drifted, 3),
        "drifted_columns": sorted(set(drifted_cols)),
        "html_report": str(html_path.relative_to(config.ROOT)) if html_path.exists() else None,
        "stats": {
            c: {
                "ref_mean": round(float(np.mean(ref_sub[c])), 4),
                "cur_mean": round(float(np.mean(cur_sub[c])), 4),
            }
            for c in cols
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_latest_drift_summary() -> Optional[dict]:
    if not SUMMARY_PATH.exists():
        return None
    try:
        return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


if __name__ == "__main__":
    ref_df = _load_reference()
    # Demo CLI check: compare the last 14 days of replay predictions against the earlier reference slice
    split_idx = max(1, int(len(ref_df) * 0.85))
    out = run_drift_check(current_df=ref_df.iloc[split_idx:], reference_df=ref_df.iloc[:split_idx])
    print(json.dumps(out, indent=2))
