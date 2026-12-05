"""ORM-модели."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def as_utc(dt: datetime) -> datetime:
    """SQLite не хранит tzinfo — считаем все сохранённые даты UTC."""
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt


class AnalysisRecord(Base):
    __tablename__ = "analysis_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, index=True)

    original_filename: Mapped[str] = mapped_column(String(255))
    original_path: Mapped[str] = mapped_column(String(512))    # относительно data/
    annotated_path: Mapped[str] = mapped_column(String(512))   # относительно data/
    image_width: Mapped[int] = mapped_column(Integer)
    image_height: Mapped[int] = mapped_column(Integer)

    model_weights: Mapped[str] = mapped_column(String(255))
    conf_threshold: Mapped[float] = mapped_column(Float)

    detections: Mapped[list] = mapped_column(JSON)       # список детекций
    counts: Mapped[dict] = mapped_column(JSON)           # {"apple": 2, ...}
    total_objects: Mapped[int] = mapped_column(Integer)
    weights_g: Mapped[dict] = mapped_column(JSON)        # вес порции по классам
    nutrition: Mapped[dict] = mapped_column(JSON)        # полный расчёт КБЖУ

    total_kcal: Mapped[float] = mapped_column(Float)
    total_protein_g: Mapped[float] = mapped_column(Float)
    total_fat_g: Mapped[float] = mapped_column(Float)
    total_carbs_g: Mapped[float] = mapped_column(Float)
    note: Mapped[str | None] = mapped_column(Text, nullable=True)
