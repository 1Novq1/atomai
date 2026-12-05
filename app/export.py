"""Экспорт истории в CSV и JSON."""
from __future__ import annotations

import csv
import io
import json
from collections.abc import Iterable

from app.config import CANONICAL_CLASSES
from app.models import AnalysisRecord, as_utc
from app.nutrition import NUTRIENT_KEYS


def record_to_dict(r: AnalysisRecord) -> dict:
    return {
        "id": r.id,
        "created_at": as_utc(r.created_at).isoformat(),
        "original_filename": r.original_filename,
        "original_image": r.original_path,
        "annotated_image": r.annotated_path,
        "image_size": [r.image_width, r.image_height],
        "model_weights": r.model_weights,
        "conf_threshold": r.conf_threshold,
        "counts": {c: int(r.counts.get(c, 0)) for c in CANONICAL_CLASSES},
        "total_objects": r.total_objects,
        "weights_g": r.weights_g,
        "nutrition": r.nutrition,
        "detections": r.detections,
        "note": r.note,
    }


def to_json(records: Iterable[AnalysisRecord]) -> str:
    payload = {"records": [record_to_dict(r) for r in records]}
    payload["count"] = len(payload["records"])
    return json.dumps(payload, ensure_ascii=False, indent=2)


CSV_COLUMNS = (
    ["id", "created_at", "original_filename", "model_weights", "conf_threshold", "total_objects"]
    + [f"{c}_count" for c in CANONICAL_CLASSES]
    + [f"{c}_weight_g" for c in CANONICAL_CLASSES]
    + [f"{c}_fdc_id" for c in CANONICAL_CLASSES]
    + ["total_weight_g"] + [f"total_{k}" for k in NUTRIENT_KEYS]
    + ["original_image", "annotated_image", "note", "detections_json", "nutrition_source", "nutrition_basis"]
)


def to_csv(records: Iterable[AnalysisRecord]) -> str:
    buf = io.StringIO()
    buf.write("﻿")  # BOM, чтобы Excel корректно открыл UTF-8
    w = csv.DictWriter(buf, fieldnames=CSV_COLUMNS)
    w.writeheader()
    for r in records:
        items = (r.nutrition or {}).get("items", {})
        total = (r.nutrition or {}).get("total", {})
        row = {
            "id": r.id,
            "created_at": as_utc(r.created_at).isoformat(),
            "original_filename": r.original_filename,
            "model_weights": r.model_weights,
            "conf_threshold": r.conf_threshold,
            "total_objects": r.total_objects,
            "total_weight_g": total.get("weight_g", 0),
            "original_image": r.original_path,
            "annotated_image": r.annotated_path,
            "note": r.note or "",
            "detections_json": json.dumps(r.detections, ensure_ascii=False),
            "nutrition_source": (r.nutrition or {}).get("source", ""),
            "nutrition_basis": (r.nutrition or {}).get("basis", ""),
        }
        for c in CANONICAL_CLASSES:
            row[f"{c}_count"] = int(r.counts.get(c, 0))
            row[f"{c}_weight_g"] = r.weights_g.get(c, 0)
            row[f"{c}_fdc_id"] = items.get(c, {}).get("fdc_id", "")
        for k in NUTRIENT_KEYS:
            row[f"total_{k}"] = total.get(k, 0)
        w.writerow(row)
    return buf.getvalue()
