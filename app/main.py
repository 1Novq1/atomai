"""FastAPI-приложение: детекция фруктов, КБЖУ, история, экспорт."""
from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.orm import Session

from app import __version__, nutrition
from app.config import CANONICAL_CLASSES, CLASS_COLORS, CLASS_LABELS_RU, settings
from app.database import get_db, init_db
from app.detector import Detection, Detector, YoloDetector, count_by_class, draw_detections
from app.export import to_csv, to_json
from app.models import AnalysisRecord
from app.schemas import NutritionRequest, RecordOut, SaveRequest
from app.storage import ImageValidationError, Storage, load_image

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("fruit")

STATIC_DIR = Path(__file__).parent / "static"
storage = Storage(settings)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings.ensure_dirs()
    init_db()
    removed = storage.cleanup_temp()
    if removed:
        log.info("Удалено устаревших временных анализов: %d", removed)
    if not hasattr(app.state, "detector"):
        app.state.detector = YoloDetector(settings)
        if settings.preload_model:
            if not Path(app.state.detector.weights).is_file():
                log.info("Local weights are not installed; health/UI available, detection requires download_weights.py")
                yield
                return
            # Прогрев в фоне, чтобы сервер стартовал сразу.
            threading.Thread(target=_safe_preload, args=(app.state.detector,), daemon=True).start()
    yield


def _safe_preload(det: YoloDetector) -> None:
    try:
        det.load()
    except Exception:  # noqa: BLE001
        log.exception("Не удалось загрузить модель при старте (повторим при первом запросе)")


app = FastAPI(title="FruitLens", version=__version__, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def get_detector(request: Request) -> Detector:
    return request.app.state.detector


def _record_out(r: AnalysisRecord) -> RecordOut:
    out = RecordOut.model_validate(r)
    out.original_url = f"/api/history/{r.id}/image/original"
    out.annotated_url = f"/api/history/{r.id}/image/annotated"
    return out


# ------------------------------------------------------------------ UI / meta
@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
def get_config(detector: Detector = Depends(get_detector)) -> dict:
    ref = nutrition.load_reference()
    return {
        "version": __version__,
        "classes": [
            {
                "id": i,
                "name": c,
                "label_ru": CLASS_LABELS_RU[c],
                "color": "#%02x%02x%02x" % CLASS_COLORS[c],
                "nutrition": ref["foods"][c],
            }
            for i, c in enumerate(CANONICAL_CLASSES)
        ],
        "nutrition_source": ref["source"],
        "nutrition_basis": ref["basis"],
        "model": detector.info,
        "max_upload_mb": settings.max_upload_mb,
    }


@app.get("/api/health")
@app.get("/health")
def health(detector: Detector = Depends(get_detector)) -> dict:
    return {"status": "ok", "model": detector.info}


# ------------------------------------------------------------------ detection
@app.post("/api/detect")
async def detect(
    file: UploadFile = File(...),
    conf: float | None = Form(None, ge=0.01, le=0.99),
    detector: Detector = Depends(get_detector),
) -> dict:
    raw = await file.read()
    try:
        image, ext = load_image(raw, settings.max_upload_mb)
    except ImageValidationError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc

    try:
        detections: list[Detection] = await run_in_threadpool(detector.detect, image, conf)
    except FileNotFoundError as exc:
        log.exception("Не найдены локальные файлы модели")
        raise HTTPException(status_code=503, detail="Файл модели не найден. Установите веса модели и перезапустите приложение.") from exc
    except Exception as exc:  # noqa: BLE001
        log.exception("Ошибка детекции")
        raise HTTPException(status_code=500, detail="Модель не смогла обработать фото. Попробуйте другое фото или перезапустите приложение.") from exc

    annotated = await run_in_threadpool(draw_detections, image, detections)
    counts = count_by_class(detections)
    weights = nutrition.default_weights(counts)
    info = detector.info
    used_conf = conf if conf is not None else info.get("conf_threshold", settings.conf_threshold)

    analysis_id, folder = storage.new_temp()
    meta = {
        "analysis_id": analysis_id,
        "original_filename": Path(file.filename or f"upload{ext}").name[:255],
        "image_width": image.width,
        "image_height": image.height,
        "model_weights": info.get("weights", "unknown"),
        "conf_threshold": used_conf,
        "detections": [d.to_dict() for d in detections],
        "counts": counts,
    }
    await run_in_threadpool(storage.write_temp, folder, raw, ext, annotated, meta)
    storage.cleanup_temp()

    return {
        **meta,
        "total_objects": len(detections),
        "default_weights_g": weights,
        "nutrition": nutrition.calculate(weights),
        "original_url": f"/api/analysis/{analysis_id}/original",
        "annotated_url": f"/api/analysis/{analysis_id}/annotated",
        "model": info,
    }


@app.get("/api/analysis/{analysis_id}/{kind}")
def analysis_image(analysis_id: str, kind: Literal["original", "annotated"]) -> FileResponse:
    folder = storage.temp_path(analysis_id)
    path = storage.temp_file(folder, kind) if folder else None
    if not path:
        raise HTTPException(404, "Анализ не найден или устарел")
    return FileResponse(path)


@app.post("/api/nutrition")
def calc_nutrition(body: NutritionRequest) -> dict:
    return nutrition.calculate(body.weights_g.model_dump())


@app.get("/api/nutrition/reference")
def nutrition_reference() -> dict:
    return nutrition.load_reference()


# ------------------------------------------------------------------ history
@app.post("/api/history", response_model=RecordOut, status_code=201)
def save_to_history(body: SaveRequest, db: Session = Depends(get_db)) -> RecordOut:
    folder = storage.temp_path(body.analysis_id)
    if not folder:
        raise HTTPException(404, "Анализ не найден или устарел — выполните распознавание заново")
    meta = storage.read_meta(folder)
    counts = {c: int(meta["counts"].get(c, 0)) for c in CANONICAL_CLASSES}
    weights = body.weights_g.model_dump() if body.weights_g else nutrition.default_weights(counts)
    calc = nutrition.calculate(weights)

    now = datetime.now(timezone.utc)
    rec = AnalysisRecord(
        created_at=now,
        original_filename=meta["original_filename"],
        original_path="",
        annotated_path="",
        image_width=meta["image_width"],
        image_height=meta["image_height"],
        model_weights=meta["model_weights"],
        conf_threshold=float(meta["conf_threshold"]),
        detections=meta["detections"],
        counts=counts,
        total_objects=sum(counts.values()),
        weights_g={c: round(float(weights[c]), 1) for c in CANONICAL_CLASSES},
        nutrition=calc,
        total_kcal=calc["total"]["kcal"],
        total_protein_g=calc["total"]["protein_g"],
        total_fat_g=calc["total"]["fat_g"],
        total_carbs_g=calc["total"]["carbs_g"],
        note=(body.note or "").strip() or None,
    )
    paths: tuple[str, str] | None = None
    try:
        db.add(rec)
        db.flush()  # получаем id
        paths = storage.persist(folder, rec.id, now.strftime("%Y%m%d_%H%M%S"))
        rec.original_path, rec.annotated_path = paths
        db.commit()
    except Exception:
        db.rollback()
        if paths:
            storage.delete(*paths)
        raise
    db.refresh(rec)
    return _record_out(rec)


@app.get("/api/history", response_model=list[RecordOut])
def list_history(db: Session = Depends(get_db)) -> list[RecordOut]:
    rows = db.scalars(select(AnalysisRecord).order_by(AnalysisRecord.created_at.desc())).all()
    return [_record_out(r) for r in rows]


def _get_record(db: Session, record_id: int) -> AnalysisRecord:
    rec = db.get(AnalysisRecord, record_id)
    if not rec:
        raise HTTPException(404, "Запись не найдена")
    return rec


@app.get("/api/history/{record_id}", response_model=RecordOut)
def get_history_item(record_id: int, db: Session = Depends(get_db)) -> RecordOut:
    return _record_out(_get_record(db, record_id))


@app.get("/api/history/{record_id}/image/{kind}")
def history_image(record_id: int, kind: Literal["original", "annotated"], db: Session = Depends(get_db)):
    rec = _get_record(db, record_id)
    path = storage.resolve(rec.original_path if kind == "original" else rec.annotated_path)
    if not path:
        raise HTTPException(404, "Файл изображения отсутствует")
    return FileResponse(path)


@app.delete("/api/history/{record_id}", status_code=204)
def delete_history_item(record_id: int, db: Session = Depends(get_db)) -> Response:
    rec = _get_record(db, record_id)
    paths = (rec.original_path, rec.annotated_path)
    db.delete(rec)
    db.commit()
    storage.delete(*paths)
    return Response(status_code=204)


# ------------------------------------------------------------------ export
def _export_response(records: list[AnalysisRecord], fmt: str, name: str) -> Response:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if fmt == "csv":
        body, media = to_csv(records), "text/csv; charset=utf-8"
    else:
        body, media = to_json(records), "application/json; charset=utf-8"
    return Response(
        content=body,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="{name}_{stamp}.{fmt}"'},
    )


@app.get("/api/export")
def export_history(
    format: Literal["csv", "json"] = "csv",
    ids: str | None = Query(None, description="Через запятую; пусто — вся история"),
    db: Session = Depends(get_db),
) -> Response:
    stmt = select(AnalysisRecord).order_by(AnalysisRecord.created_at.asc())
    if ids:
        try:
            id_list = [int(x) for x in ids.split(",") if x.strip()]
        except ValueError as exc:
            raise HTTPException(422, "ids должен быть списком чисел через запятую") from exc
        stmt = stmt.where(AnalysisRecord.id.in_(id_list))
    records = list(db.scalars(stmt).all())
    return _export_response(records, format, "fruit_history" if not ids else "fruit_selected")


@app.get("/api/history/{record_id}/export")
def export_one(record_id: int, format: Literal["csv", "json"] = "json", db: Session = Depends(get_db)) -> Response:
    rec = _get_record(db, record_id)
    return _export_response([rec], format, f"fruit_record_{record_id}")
