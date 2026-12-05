"""Pydantic-схемы API."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.config import CANONICAL_CLASSES
from app.models import as_utc


class WeightsIn(BaseModel):
    apple: float = Field(0, ge=0, le=100_000)
    banana: float = Field(0, ge=0, le=100_000)
    pear: float = Field(0, ge=0, le=100_000)
    orange: float = Field(0, ge=0, le=100_000)


class NutritionRequest(BaseModel):
    weights_g: WeightsIn


class SaveRequest(BaseModel):
    analysis_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    weights_g: WeightsIn | None = None
    note: str | None = Field(None, max_length=1000)


class RecordOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    created_at: datetime
    original_filename: str
    image_width: int
    image_height: int
    model_weights: str
    conf_threshold: float
    detections: list
    counts: dict
    total_objects: int
    weights_g: dict
    nutrition: dict
    total_kcal: float
    total_protein_g: float
    total_fat_g: float
    total_carbs_g: float
    note: str | None
    original_url: str = ""
    annotated_url: str = ""

    @field_validator("created_at")
    @classmethod
    def _utc(cls, v: datetime) -> datetime:
        return as_utc(v)

    @field_validator("counts")
    @classmethod
    def _full_counts(cls, v: dict) -> dict:
        return {c: int(v.get(c, 0)) for c in CANONICAL_CLASSES}
