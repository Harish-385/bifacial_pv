"""SQLAlchemy ORM models matching the precomputed bifacial PV tables."""

from datetime import datetime
from sqlalchemy import DateTime, Float, ForeignKey, Integer, String
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db import Base


class Measurement(Base):
    __tablename__ = "measurements"

    ts: Mapped[datetime] = mapped_column(DateTime, primary_key=True)
    front_w_m2: Mapped[float] = mapped_column(Float, nullable=False)
    rear_w_m2: Mapped[float] = mapped_column(Float, nullable=False)
    module_c: Mapped[float] = mapped_column(Float, nullable=False)
    air_c: Mapped[float] = mapped_column(Float, nullable=False)
    wind_ms: Mapped[float] = mapped_column(Float, nullable=False)
    dc_power_kw: Mapped[float] = mapped_column(Float, nullable=False)
    split: Mapped[str] = mapped_column(String(16), nullable=False, index=True)
    season: Mapped[str] = mapped_column(String(16), nullable=False, index=True)

    prediction: Mapped["Prediction | None"] = relationship(
        back_populates="measurement", uselist=False
    )


class Prediction(Base):
    __tablename__ = "predictions"

    ts: Mapped[datetime] = mapped_column(
        DateTime,
        ForeignKey("measurements.ts", ondelete="CASCADE"),
        primary_key=True,
    )
    rear_hat: Mapped[float] = mapped_column(Float, nullable=False)
    p_a: Mapped[float] = mapped_column(Float, nullable=False)
    p_b: Mapped[float] = mapped_column(Float, nullable=False)
    p_c: Mapped[float] = mapped_column(Float, nullable=False)
    lo: Mapped[float] = mapped_column(Float, nullable=False)
    hi: Mapped[float] = mapped_column(Float, nullable=False)

    measurement: Mapped["Measurement"] = relationship(back_populates="prediction")


class ModelMetric(Base):
    __tablename__ = "model_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    task: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    model: Mapped[str] = mapped_column(String(64), nullable=False)
    scope: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    metric: Mapped[str] = mapped_column(String(64), nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)


class OutageResult(Base):
    __tablename__ = "outage_results"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    outage: Mapped[str] = mapped_column(String(32), nullable=False)
    method: Mapped[str] = mapped_column(String(64), nullable=False)
    rear_ae: Mapped[float] = mapped_column(Float, nullable=False)
    pow_ae: Mapped[float] = mapped_column(Float, nullable=False)


class Propagation(Base):
    __tablename__ = "propagation"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    rear_bias_pct: Mapped[float] = mapped_column(Float, nullable=False)
    power_mae: Mapped[float] = mapped_column(Float, nullable=False)
    energy_error_pct: Mapped[float] = mapped_column(Float, nullable=False)


class FeatureImportance(Base):
    __tablename__ = "feature_importance"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    feature: Mapped[str] = mapped_column(String(64), nullable=False)
    value: Mapped[float] = mapped_column(Float, nullable=False)
