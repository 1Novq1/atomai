"""Расчёт КБЖУ по справочнику USDA FoodData Central (значения на 100 г)."""
from __future__ import annotations

import json
import math
from decimal import Decimal, ROUND_HALF_UP
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.config import CANONICAL_CLASSES, CLASS_LABELS_RU

NUTRITION_FILE = Path(__file__).parent / "resources" / "usda_fdc_nutrition.json"
NUTRIENT_KEYS = ("kcal", "protein_g", "fat_g", "carbs_g", "fiber_g")


@lru_cache(maxsize=1)
def load_reference() -> dict[str, Any]:
    with NUTRITION_FILE.open(encoding="utf-8") as f:
        data = json.load(f)
    missing = set(CANONICAL_CLASSES) - set(data["foods"])
    if missing:
        raise RuntimeError(f"В справочнике КБЖУ нет классов: {missing}")
    for cls, food in data["foods"].items():
        food["fdc_url"] = f"https://fdc.nal.usda.gov/food-details/{food['fdc_id']}/nutrients"
        food["label_ru"] = CLASS_LABELS_RU.get(cls, cls)
    return data


def default_weights(counts: dict[str, int]) -> dict[str, float]:
    """Вес порции по умолчанию = количество × средний вес одного плода (USDA portion)."""
    foods = load_reference()["foods"]
    return {c: float(counts.get(c, 0) * foods[c]["default_piece_g"]) for c in CANONICAL_CLASSES}


def calculate(weights_g: dict[str, float]) -> dict[str, Any]:
    """Считает КБЖУ для заданного веса (в граммах) каждого класса."""
    ref = load_reference()
    items: dict[str, Any] = {}
    total = {k: Decimal("0") for k in NUTRIENT_KEYS}
    total_weight = 0.0
    for cls in CANONICAL_CLASSES:
        w = float(weights_g.get(cls, 0) or 0)
        if not math.isfinite(w) or w < 0:
            raise ValueError(f"Вес для '{cls}' не может быть отрицательным")
        food = ref["foods"][cls]
        scaled = {k: Decimal(str(food["per_100g"][k])) * Decimal(str(w)) / 100 for k in NUTRIENT_KEYS}
        values = {k: float(v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)) for k, v in scaled.items()}
        for k in NUTRIENT_KEYS:
            total[k] += scaled[k]
        total_weight += w
        items[cls] = {
            "weight_g": round(w, 1),
            "fdc_id": food["fdc_id"],
            "fdc_url": food["fdc_url"],
            "description": food["description"],
            "per_100g": food["per_100g"],
            **values,
        }
    return {
        "source": ref["source"],
        "basis": ref["basis"],
        "items": items,
        "total": {"weight_g": round(total_weight, 1), **{k: float(v.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)) for k, v in total.items()}},
    }
