"""MLflow Experiment Tracking & Champion/Challenger Model Registry for Stage 2 LightGBM.

Logs the current Stage 2 LightGBM model (`combined_models/models/live_model.txt` + metadata +
metrics CSV) into MLflow (`MLFLOW_TRACKING_URI`, defaults to local `./mlruns`) and compares
validation ROC-AUC against the registered Champion before promoting.

CLI usage:
    .\\venv\\Scripts\\python.exe -m mlops.track_stage2
"""
import json
import os
from pathlib import Path
import time

import mlflow
import pandas as pd

import config

LIVE_DIR = config.ROOT / "combined_models" / "models"
OUT_DIR = config.ROOT / "combined_models" / "outputs"
EXPERIMENT_NAME = "bengaluru-waterlogging-stage2"
MODEL_NAME = "bengaluru-flood-stage2-lgbm"


def log_stage2_model(run_name: str | None = None, promote_if_better: bool = True) -> dict:
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)
    else:
        db_path = (config.ROOT / "mlflow.db").resolve().as_posix()
        mlflow.set_tracking_uri(f"sqlite:///{db_path}")

    mlflow.set_experiment(EXPERIMENT_NAME)

    meta_path = LIVE_DIR / "live_model.json"
    model_path = LIVE_DIR / "live_model.txt"
    metrics_csv = OUT_DIR / "live_model_metrics.csv"
    if not meta_path.exists() or not model_path.exists():
        raise FileNotFoundError("live_model.json / live_model.txt not found in combined_models/models/")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    metrics_dict: dict[str, float] = {}
    if metrics_csv.exists():
        mdf = pd.read_csv(metrics_csv)
        for col in mdf.columns:
            if pd.api.types.is_numeric_dtype(mdf[col]):
                val = mdf[col].dropna()
                if not val.empty:
                    metrics_dict[f"eval_{col}"] = round(float(val.iloc[-1]), 5)

    for k, v in meta.get("risk_levels", {}).items():
        if isinstance(v, (int, float)):
            metrics_dict[f"threshold_{k}"] = float(v)

    # Check current Champion AUC in previous runs for Champion vs Challenger gate
    client = mlflow.tracking.MlflowClient()
    exp = client.get_experiment_by_name(EXPERIMENT_NAME)
    best_prev_auc = -1.0
    if exp is not None:
        prev_runs = client.search_runs(
            [exp.experiment_id], order_by=["start_time DESC"], max_results=20
        )
        for r in prev_runs:
            for mk, mv in r.data.metrics.items():
                if "auc" in mk.lower() and mv > best_prev_auc:
                    best_prev_auc = float(mv)

    cur_auc = max((v for k, v in metrics_dict.items() if "auc" in k.lower()), default=0.0)
    is_champion = promote_if_better and (cur_auc >= best_prev_auc)

    rname = run_name or f"stage2-lgbm-{time.strftime('%Y%m%d-%H%M%S')}"
    with mlflow.start_run(run_name=rname) as run:
        mlflow.log_params({
            "model_type": "LightGBM",
            "n_features": len(meta.get("features", [])),
            "base_rate": meta.get("base_rate", 0.0),
            "champion_gate_passed": is_champion,
        })
        if metrics_dict:
            mlflow.log_metrics(metrics_dict)
        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_artifact(str(meta_path), artifact_path="model")
        if metrics_csv.exists():
            mlflow.log_artifact(str(metrics_csv), artifact_path="evaluation")
        mlflow.set_tag("stage", "champion" if is_champion else "challenger")

        return {
            "run_id": run.info.run_id,
            "experiment": EXPERIMENT_NAME,
            "tracking_uri": mlflow.get_tracking_uri(),
            "metrics_logged": metrics_dict,
            "champion_gate_passed": is_champion,
            "best_previous_auc": round(best_prev_auc, 4) if best_prev_auc >= 0 else None,
        }


if __name__ == "__main__":
    print(json.dumps(log_stage2_model(), indent=2))
