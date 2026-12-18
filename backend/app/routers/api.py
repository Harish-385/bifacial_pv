"""REST API endpoints serving precomputed bifacial PV data and model results."""

from datetime import datetime, time, timedelta
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import (
    FeatureImportance,
    Measurement,
    ModelMetric,
    OutageResult,
    Prediction,
    Propagation,
)

router = APIRouter(prefix="/api", tags=["bifacial"])

Resolution = Literal["auto", "15m", "1h", "1d"]


def _parse_dt(value: str | None, is_end: bool = False) -> datetime | None:
    """Parse an ISO date or datetime string; extend date-only end bounds to 23:59:59."""
    if not value:
        return None
    raw = value.strip()
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError as exc:
        raise HTTPException(
            status_code=400, detail=f"Invalid date/datetime format: {value}"
        ) from exc

    if is_end and len(raw) == 10:
        dt = datetime.combine(dt.date(), time(23, 59, 59))
    return dt


def _choose_resolution(
    requested: Resolution, span: timedelta, for_predictions: bool = False
) -> Literal["15m", "1h", "1d"]:
    """Pick chart sampling resolution automatically for long time ranges."""
    if requested != "auto":
        return requested
    days = span.total_seconds() / 86400.0
    if days <= 14:
        return "15m"
    if for_predictions:
        return "1h" if days <= 210 else "1d"
    return "1h" if days <= 120 else "1d"


@router.get("/health")
def health(db: Session = Depends(get_db)) -> dict:
    """Verify database connectivity and report seeded table row counts."""
    db.execute(text("SELECT 1"))
    counts = {
        "measurements": db.scalar(select(func.count()).select_from(Measurement)) or 0,
        "predictions": db.scalar(select(func.count()).select_from(Prediction)) or 0,
        "model_metrics": db.scalar(select(func.count()).select_from(ModelMetric)) or 0,
        "outage_results": db.scalar(select(func.count()).select_from(OutageResult)) or 0,
        "propagation": db.scalar(select(func.count()).select_from(Propagation)) or 0,
        "feature_importance": db.scalar(
            select(func.count()).select_from(FeatureImportance)
        )
        or 0,
    }
    return {"status": "ok", "database": "connected", "counts": counts}


@router.get("/series")
def get_series(
    start: str | None = Query(default=None, description="Start date/time (ISO)"),
    end: str | None = Query(default=None, description="End date/time (ISO)"),
    resolution: Resolution = Query(default="auto"),
    db: Session = Depends(get_db),
) -> dict:
    """Return time-series measurements with optional date filtering and downsampling."""
    start_dt = _parse_dt(start, is_end=False)
    end_dt = _parse_dt(end, is_end=True)

    bounds_row = db.execute(
        select(func.min(Measurement.ts), func.max(Measurement.ts))
    ).one()
    global_min, global_max = bounds_row[0], bounds_row[1]

    if global_min is None or global_max is None:
        return {
            "resolution": "15m",
            "total_raw_points": 0,
            "returned_points": 0,
            "min_ts": None,
            "max_ts": None,
            "items": [],
        }

    eff_start = start_dt or global_min
    eff_end = end_dt or global_max

    filters = []
    if start_dt is not None:
        filters.append(Measurement.ts >= start_dt)
    if end_dt is not None:
        filters.append(Measurement.ts <= end_dt)

    total_raw = (
        db.scalar(select(func.count()).select_from(Measurement).where(*filters)) or 0
    )
    resolved = _choose_resolution(resolution, eff_end - eff_start, for_predictions=False)

    if resolved == "15m":
        rows = db.execute(
            select(Measurement).where(*filters).order_by(Measurement.ts.asc())
        ).scalars()
        items = [
            {
                "ts": r.ts.isoformat(),
                "front_w_m2": r.front_w_m2,
                "rear_w_m2": r.rear_w_m2,
                "module_c": r.module_c,
                "air_c": r.air_c,
                "wind_ms": r.wind_ms,
                "dc_power_kw": r.dc_power_kw,
                "split": r.split,
                "season": r.season,
            }
            for r in rows
        ]
    else:
        trunc_unit = "hour" if resolved == "1h" else "day"
        bucket = func.date_trunc(trunc_unit, Measurement.ts).label("bucket")
        stmt = (
            select(
                bucket,
                func.avg(Measurement.front_w_m2).label("front_w_m2"),
                func.avg(Measurement.rear_w_m2).label("rear_w_m2"),
                func.avg(Measurement.module_c).label("module_c"),
                func.avg(Measurement.air_c).label("air_c"),
                func.avg(Measurement.wind_ms).label("wind_ms"),
                func.avg(Measurement.dc_power_kw).label("dc_power_kw"),
                func.max(Measurement.split).label("split"),
                func.max(Measurement.season).label("season"),
            )
            .where(*filters)
            .group_by(bucket)
            .order_by(bucket.asc())
        )
        rows = db.execute(stmt).all()
        items = [
            {
                "ts": r.bucket.isoformat(),
                "front_w_m2": float(r.front_w_m2),
                "rear_w_m2": float(r.rear_w_m2),
                "module_c": float(r.module_c),
                "air_c": float(r.air_c),
                "wind_ms": float(r.wind_ms),
                "dc_power_kw": float(r.dc_power_kw),
                "split": r.split,
                "season": r.season,
            }
            for r in rows
        ]

    return {
        "resolution": resolved,
        "total_raw_points": total_raw,
        "returned_points": len(items),
        "min_ts": global_min.isoformat(),
        "max_ts": global_max.isoformat(),
        "items": items,
    }


@router.get("/predictions")
def get_predictions(
    start: str | None = Query(default=None, description="Start date/time (ISO)"),
    end: str | None = Query(default=None, description="End date/time (ISO)"),
    resolution: Resolution = Query(default="auto"),
    db: Session = Depends(get_db),
) -> dict:
    """Return measured and predicted rear irradiance, power A/B/C, and 90% interval."""
    start_dt = _parse_dt(start, is_end=False)
    end_dt = _parse_dt(end, is_end=True)

    bounds_row = db.execute(
        select(func.min(Prediction.ts), func.max(Prediction.ts))
    ).one()
    global_min, global_max = bounds_row[0], bounds_row[1]

    if global_min is None or global_max is None:
        return {
            "resolution": "15m",
            "total_raw_points": 0,
            "returned_points": 0,
            "min_ts": None,
            "max_ts": None,
            "items": [],
        }

    eff_start = start_dt or global_min
    eff_end = end_dt or global_max

    filters = []
    if start_dt is not None:
        filters.append(Prediction.ts >= start_dt)
    if end_dt is not None:
        filters.append(Prediction.ts <= end_dt)

    total_raw = (
        db.scalar(select(func.count()).select_from(Prediction).where(*filters)) or 0
    )
    resolved = _choose_resolution(resolution, eff_end - eff_start, for_predictions=True)

    if resolved == "15m":
        stmt = (
            select(
                Prediction.ts,
                Measurement.front_w_m2,
                Measurement.rear_w_m2,
                Prediction.rear_hat,
                Measurement.dc_power_kw,
                Prediction.p_a,
                Prediction.p_b,
                Prediction.p_c,
                Prediction.lo,
                Prediction.hi,
                Measurement.season,
            )
            .join(Measurement, Prediction.ts == Measurement.ts)
            .where(*filters)
            .order_by(Prediction.ts.asc())
        )
        rows = db.execute(stmt).all()
        items = [
            {
                "ts": r.ts.isoformat(),
                "front_w_m2": r.front_w_m2,
                "rear_w_m2": r.rear_w_m2,
                "rear_hat": r.rear_hat,
                "dc_power_kw": r.dc_power_kw,
                "p_a": r.p_a,
                "p_b": r.p_b,
                "p_c": r.p_c,
                "lo": r.lo,
                "hi": r.hi,
                "season": r.season,
            }
            for r in rows
        ]
    else:
        trunc_unit = "hour" if resolved == "1h" else "day"
        bucket = func.date_trunc(trunc_unit, Prediction.ts).label("bucket")
        stmt = (
            select(
                bucket,
                func.avg(Measurement.front_w_m2).label("front_w_m2"),
                func.avg(Measurement.rear_w_m2).label("rear_w_m2"),
                func.avg(Prediction.rear_hat).label("rear_hat"),
                func.avg(Measurement.dc_power_kw).label("dc_power_kw"),
                func.avg(Prediction.p_a).label("p_a"),
                func.avg(Prediction.p_b).label("p_b"),
                func.avg(Prediction.p_c).label("p_c"),
                func.avg(Prediction.lo).label("lo"),
                func.avg(Prediction.hi).label("hi"),
                func.max(Measurement.season).label("season"),
            )
            .join(Measurement, Prediction.ts == Measurement.ts)
            .where(*filters)
            .group_by(bucket)
            .order_by(bucket.asc())
        )
        rows = db.execute(stmt).all()
        items = [
            {
                "ts": r.bucket.isoformat(),
                "front_w_m2": float(r.front_w_m2),
                "rear_w_m2": float(r.rear_w_m2),
                "rear_hat": float(r.rear_hat),
                "dc_power_kw": float(r.dc_power_kw),
                "p_a": float(r.p_a),
                "p_b": float(r.p_b),
                "p_c": float(r.p_c),
                "lo": float(r.lo),
                "hi": float(r.hi),
                "season": r.season,
            }
            for r in rows
        ]

    return {
        "resolution": resolved,
        "total_raw_points": total_raw,
        "returned_points": len(items),
        "min_ts": global_min.isoformat(),
        "max_ts": global_max.isoformat(),
        "items": items,
    }


@router.get("/metrics")
def get_metrics(
    task: str | None = Query(
        default=None,
        description="Filter by task: rear, power, parametric, uncertainty, summary",
    ),
    scope: str | None = Query(default=None, description="Optional scope filter"),
    db: Session = Depends(get_db),
) -> dict:
    """Return model comparison and evaluation metrics."""
    stmt = select(ModelMetric)
    if task is not None:
        stmt = stmt.where(ModelMetric.task == task)
    if scope is not None:
        stmt = stmt.where(ModelMetric.scope == scope)
    stmt = stmt.order_by(ModelMetric.id.asc())

    rows = db.execute(stmt).scalars().all()
    return {
        "items": [
            {
                "task": r.task,
                "model": r.model,
                "scope": r.scope,
                "metric": r.metric,
                "value": r.value,
            }
            for r in rows
        ]
    }


@router.get("/outage-summary")
def get_outage_summary(db: Session = Depends(get_db)) -> dict:
    """Return simulated sensor outage results across outage durations and methods."""
    rows = db.execute(select(OutageResult).order_by(OutageResult.id.asc())).scalars().all()
    return {
        "items": [
            {
                "outage": r.outage,
                "method": r.method,
                "rear_ae": r.rear_ae,
                "pow_ae": r.pow_ae,
            }
            for r in rows
        ]
    }


@router.get("/propagation")
def get_propagation(db: Session = Depends(get_db)) -> dict:
    """Return rear-irradiance bias error-propagation sensitivity curve."""
    rows = (
        db.execute(select(Propagation).order_by(Propagation.rear_bias_pct.asc()))
        .scalars()
        .all()
    )
    return {
        "items": [
            {
                "rear_bias_pct": r.rear_bias_pct,
                "power_mae": r.power_mae,
                "energy_error_pct": r.energy_error_pct,
            }
            for r in rows
        ]
    }


@router.get("/importance")
def get_importance(
    model: str | None = Query(
        default=None, description="Model filter: rear or power"
    ),
    db: Session = Depends(get_db),
) -> dict:
    """Return SHAP feature importances for rear or power models."""
    stmt = select(FeatureImportance)
    if model is not None:
        stmt = stmt.where(FeatureImportance.model == model)
    stmt = stmt.order_by(FeatureImportance.model.asc(), FeatureImportance.value.desc())
    rows = db.execute(stmt).scalars().all()
    return {
        "items": [
            {
                "model": r.model,
                "feature": r.feature,
                "value": r.value,
            }
            for r in rows
        ]
    }
