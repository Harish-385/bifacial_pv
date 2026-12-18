"""Idempotent database seeder loading precomputed CSV and JSON files into PostgreSQL."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import pandas as pd
from sqlalchemy import text

from app.db import Base, SessionLocal, engine
from app.models import (
    FeatureImportance,
    Measurement,
    ModelMetric,
    OutageResult,
    Prediction,
    Propagation,
)

SEASON_MAP = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn",
}


def resolve_data_dir() -> Path:
    """Resolve the data directory from DATA_DIR env var or repository layout."""
    env_dir = os.getenv("DATA_DIR")
    if env_dir:
        return Path(env_dir)
    return Path(__file__).resolve().parents[2] / "data"


def flatten_results_json(results: dict) -> list[dict]:
    """Flatten nested results.json metrics into rows for model_metrics."""
    rows: list[dict] = []

    def add(task: str, model: str, scope: str, metric: str, value: float | int) -> None:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            rows.append(
                {
                    "task": task,
                    "model": model,
                    "scope": scope,
                    "metric": metric,
                    "value": float(value),
                }
            )

    for model_name, metrics_dict in results.get("rear_reconstruction_test", {}).items():
        for metric_name, val in metrics_dict.items():
            add("rear", model_name, "test", metric_name, val)

    best_rear = results.get("config", {}).get("best_rear_model", "RandomForest")
    for metric_name, val in results.get("rear_oof_train", {}).items():
        add("rear", best_rear, "oof_train", metric_name, val)

    for model_name, metrics_dict in results.get("power_test", {}).items():
        for metric_name, val in metrics_dict.items():
            add("power", model_name, "test", metric_name, val)

    for model_name, val in results.get("energy_error_pct_test", {}).items():
        add("power", model_name, "test", "energy_error_pct", val)

    for season_name, season_dict in results.get("power_test_by_season", {}).items():
        for key, val in season_dict.items():
            if key == "n":
                add("power", "all", f"season:{season_name}", "n", val)
            elif isinstance(val, dict):
                for metric_name, mval in val.items():
                    add("power", key, f"season:{season_name}", metric_name, mval)

    param = results.get("parametric_E2848_style", {})
    if "phi_bifaciality_fit" in param:
        add("parametric", "E2848", "fit", "phi_bifaciality_fit", param["phi_bifaciality_fit"])
    for model_name, metrics_dict in param.get("test", {}).items():
        for metric_name, val in metrics_dict.items():
            add("parametric", model_name, "test", metric_name, val)
    for season_name, models_dict in param.get("by_season_capacity_ratio", {}).items():
        for model_name, val in models_dict.items():
            add(
                "parametric",
                model_name,
                f"season:{season_name}",
                "capacity_ratio_meas_over_model",
                val,
            )
    for month_name, models_dict in param.get("by_month_capacity_ratio", {}).items():
        for model_name, val in models_dict.items():
            add(
                "parametric",
                model_name,
                f"month:{month_name}",
                "capacity_ratio_meas_over_model",
                val,
            )

    unc = results.get("uncertainty_C_retrained", {})
    for method_name, method_dict in unc.items():
        if not isinstance(method_dict, dict):
            continue
        for k, v in method_dict.items():
            if isinstance(v, (int, float)):
                add("uncertainty", method_name, "test", k, v)
        for season_name, vals in method_dict.get("by_season", {}).items():
            for k, v in vals.items():
                add("uncertainty", method_name, f"season:{season_name}", k, v)
        for irr_bin, vals in method_dict.get("by_irradiance", {}).items():
            for k, v in vals.items():
                add("uncertainty", method_name, f"irradiance:{irr_bin}", k, v)

    prop_sum = results.get("propagation_summary", {})
    for k, v in prop_sum.items():
        add("summary", "propagation", "overall", k, v)

    for scalar_key in ("rear_relerr_median_abs_pct", "rear_error_induced_power_sd_kW_mean"):
        if scalar_key in results:
            add("summary", "overall", "overall", scalar_key, results[scalar_key])

    cfg = results.get("config", {})
    for k in ("train_rows", "test_rows", "const_ratio"):
        if k in cfg:
            add("summary", "config", "overall", k, cfg[k])

    return rows


def parse_outage_summary(path: Path) -> list[dict]:
    """Parse two-level header outage_summary.csv into normalized rows."""
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = list(csv.reader(f))

    # Row 0: metric group (,rear_AE,...,pow_AE,...)
    # Row 1: method names (method,ConstRatio,LOCF_ratio,LOCF_raw,ML_reconstruction,...)
    # Row 2: index label (outage,,,,,,,,)
    # Row 3+: outage values
    groups = reader[0]
    methods = reader[1]
    grouped: dict[tuple[str, str], dict[str, float]] = {}

    for row in reader[3:]:
        if not row or not row[0].strip():
            continue
        outage = row[0].strip()
        for col_idx in range(1, len(row)):
            metric_group = groups[col_idx].strip().lower()
            method_name = methods[col_idx].strip()
            if not metric_group or not method_name:
                continue
            key = (outage, method_name)
            entry = grouped.setdefault(key, {"outage": outage, "method": method_name})
            entry[metric_group] = float(row[col_idx])

    return list(grouped.values())


def seed_all(data_dir: Path | None = None, *, initial_only: bool = False) -> dict[str, int]:
    """Load precomputed datasets. In initial-only mode require entirely new tables."""
    data_path = data_dir or resolve_data_dir()
    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    # 1. measurements (filter June 2019: ts >= 2019-07-01)
    meas_df = pd.read_csv(data_path / "BEST_Row9_.csv", parse_dates=["timestamp"])
    meas_df = meas_df[meas_df["timestamp"] >= pd.Timestamp("2019-07-01")].sort_values(
        "timestamp"
    )
    meas_df["season"] = meas_df["timestamp"].dt.month.map(SEASON_MAP)

    measurement_rows = [
        {
            "ts": row.timestamp.to_pydatetime(),
            "front_w_m2": float(row.front_W_m2),
            "rear_w_m2": float(row.rear_W_m2),
            "module_c": float(row.module_C),
            "air_c": float(row.srrl_air_C),
            "wind_ms": float(row.srrl_wind_m_s),
            "dc_power_kw": float(row.dc_power_kW),
            "split": str(row.split),
            "season": str(row.season),
        }
        for row in meas_df.itertuples(index=False)
    ]

    # 2. predictions
    pred_df = pd.read_csv(
        data_path / "test_predictions.csv", parse_dates=["timestamp"]
    ).sort_values("timestamp")
    prediction_rows = [
        {
            "ts": row.timestamp.to_pydatetime(),
            "rear_hat": float(row.rear_hat),
            "p_a": float(row.pA),
            "p_b": float(row.pB),
            "p_c": float(row.pC),
            "lo": float(row.lo),
            "hi": float(row.hi),
        }
        for row in pred_df.itertuples(index=False)
    ]

    # 3. model_metrics
    with (data_path / "results.json").open("r", encoding="utf-8") as f:
        results_json = json.load(f)
    metric_rows = flatten_results_json(results_json)

    # 4. outage_results
    outage_rows = parse_outage_summary(data_path / "outage_summary.csv")

    # 5. propagation
    prop_df = pd.read_csv(data_path / "error_propagation_bias.csv")
    propagation_rows = [
        {
            "rear_bias_pct": float(row.rear_bias_pct),
            "power_mae": float(row.power_MAE),
            "energy_error_pct": float(row.energy_error_pct),
        }
        for row in prop_df.itertuples(index=False)
    ]

    # 6. feature_importance
    shap_rear = pd.read_csv(data_path / "shap_rear_model.csv")
    shap_power = pd.read_csv(data_path / "shap_power_model.csv")
    importance_rows = [
        {
            "model": "rear",
            "feature": str(row.feature),
            "value": float(row.mean_abs_shap_rear_model),
        }
        for row in shap_rear.itertuples(index=False)
    ] + [
        {
            "model": "power",
            "feature": str(row.feature),
            "value": float(row.mean_abs_shap_power_modelC),
        }
        for row in shap_power.itertuples(index=False)
    ]

    with SessionLocal() as db:
        # Keep table creation and inserts atomic. With checkfirst=False, PostgreSQL
        # rejects existing tables instead of allowing an accidental second import.
        Base.metadata.create_all(bind=db.connection(), checkfirst=not initial_only)
        if not initial_only:
            db.execute(
                text(
                    "TRUNCATE TABLE predictions, measurements, model_metrics, "
                    "outage_results, propagation, feature_importance RESTART IDENTITY CASCADE"
                )
            )
        db.bulk_insert_mappings(Measurement, measurement_rows)
        db.bulk_insert_mappings(Prediction, prediction_rows)
        db.bulk_insert_mappings(ModelMetric, metric_rows)
        db.bulk_insert_mappings(OutageResult, outage_rows)
        db.bulk_insert_mappings(Propagation, propagation_rows)
        db.bulk_insert_mappings(FeatureImportance, importance_rows)
        db.commit()

    counts = {
        "measurements": len(measurement_rows),
        "predictions": len(prediction_rows),
        "model_metrics": len(metric_rows),
        "outage_results": len(outage_rows),
        "propagation": len(propagation_rows),
        "feature_importance": len(importance_rows),
    }
    return counts


if __name__ == "__main__":
    inserted = seed_all()
    print("Seed completed:", json.dumps(inserted, indent=2))
