"""Обёртка над Ultralytics YOLO с маппингом классов модели на 4 класса приложения.

Логика выбора весов:
  1. FRUIT_WEIGHTS (env), если задан;
  2. weights/best.pt — кастомная модель с классами 0..3 (apple, banana, pear, orange);
  3. yolo11n.pt (COCO) с фильтрацией классов 47=apple, 46=banana, 49=orange.

Маппинг «id класса модели -> класс приложения»:
  1. FRUIT_CLASS_MAP="0:apple,1:banana,2:pear,3:orange" (env), если задан;
  2. по именам классов модели (работает и для COCO, и для best.pt с именами);
  3. для 4-классовой модели без распознаваемых имён — порядок 0..3 = CANONICAL_CLASSES.
"""
from __future__ import annotations

import logging
import os
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageDraw, ImageFont

from app.config import CANONICAL_CLASSES, CLASS_COLORS, COCO_CLASS_MAP, Settings

log = logging.getLogger(__name__)

# Синонимы имён классов, которые могут встретиться в кастомных датасетах.
NAME_ALIASES: dict[str, str] = {
    "apple": "apple", "apples": "apple", "яблоко": "apple",
    "banana": "banana", "bananas": "banana", "банан": "banana",
    "pear": "pear", "pears": "pear", "груша": "pear",
    "orange": "orange", "oranges": "orange", "апельсин": "orange",
}


@dataclass
class Detection:
    class_id: int          # индекс канонического класса 0..3
    class_name: str        # apple | banana | pear | orange
    confidence: float
    bbox: list[float]      # [x1, y1, x2, y2] в пикселях исходного изображения
    model_class_id: int    # исходный id класса в модели (например, 47 для COCO apple)

    def to_dict(self) -> dict:
        return asdict(self)


class Detector(Protocol):
    @property
    def info(self) -> dict: ...

    def detect(self, image: Image.Image, conf: float | None = None) -> list[Detection]: ...


def build_class_map(model_names: dict[int, str], override: dict[int, str] | None) -> dict[int, str]:
    if override:
        return dict(override)
    mapping: dict[int, str] = {}
    for idx, name in model_names.items():
        canon = NAME_ALIASES.get(str(name).strip().lower())
        if canon:
            mapping[int(idx)] = canon
    if mapping:
        return mapping
    if len(model_names) == len(CANONICAL_CLASSES):
        return {i: c for i, c in enumerate(CANONICAL_CLASSES)}
    # Последний вариант — стандартный COCO-маппинг.
    return dict(COCO_CLASS_MAP)


def resolve_weights(settings: Settings) -> str:
    if settings.weights_path:
        return settings.weights_path
    best = settings.weights_dir / "best.pt"
    if best.exists():
        return str(best)
    local_fallback = settings.weights_dir / settings.fallback_weights
    # Ultralytics скачает официальный asset по указанному пути, если файла нет.
    return str(local_fallback)


class YoloDetector:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._model = None
        self._lock = threading.Lock()
        self.weights = resolve_weights(settings)
        self.class_map: dict[int, str] = {}
        self.model_names: dict[int, str] = {}

    def load(self):
        if self._model is not None:
            return self._model
        if not Path(self.weights).is_file():
            raise FileNotFoundError(f"Local weights missing: {self.weights}. Run scripts/download_weights.py first.")
        with self._lock:
            if self._model is None:
                os.environ["YOLO_OFFLINE"] = "true"
                config_dir = Path(os.environ.setdefault("YOLO_CONFIG_DIR", str(self.settings.data_dir / ".ultralytics")))
                config_dir.mkdir(parents=True, exist_ok=True)
                from ultralytics import YOLO, settings as yolo_settings  # импорт тяжёлый — откладываем
                yolo_settings.update({"sync": False})

                log.info("Загрузка модели YOLO: %s", self.weights)
                model = YOLO(self.weights)
                self.model_names = {int(k): str(v) for k, v in model.names.items()}
                self.class_map = build_class_map(self.model_names, self.settings.class_map_override)
                log.info("Маппинг классов: %s", self.class_map)
                self._model = model
        return self._model

    @property
    def loaded(self) -> bool:
        return self._model is not None

    @property
    def info(self) -> dict:
        return {
            "weights": Path(self.weights).name,
            "custom": Path(self.weights).name != self.settings.fallback_weights,
            "loaded": self.loaded,
            "class_map": {str(k): v for k, v in self.class_map.items()},
            "supported_classes": sorted(set(self.class_map.values()), key=CANONICAL_CLASSES.index)
            if self.class_map else None,
            "conf_threshold": self.settings.conf_threshold,
        }

    def detect(self, image: Image.Image, conf: float | None = None) -> list[Detection]:
        model = self.load()
        conf = self.settings.conf_threshold if conf is None else conf
        results = model.predict(
            source=image,
            conf=conf,
            iou=self.settings.iou_threshold,
            imgsz=self.settings.imgsz,
            device=self.settings.device,
            max_det=300, augment=False, half=False, rect=True,
            classes=sorted(self.class_map.keys()),
            verbose=False,
        )
        detections: list[Detection] = []
        for r in results:
            if r.boxes is None:
                continue
            for xyxy, c, cls in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
                name = self.class_map.get(int(cls))
                if name is None:
                    continue
                detections.append(
                    Detection(
                        class_id=CANONICAL_CLASSES.index(name),
                        class_name=name,
                        confidence=float(c),
                        bbox=[float(v) for v in xyxy],
                        model_class_id=int(cls),
                    )
                )
        detections.sort(key=lambda d: d.confidence, reverse=True)
        return detections


def count_by_class(detections: list[Detection] | list[dict]) -> dict[str, int]:
    counts = {c: 0 for c in CANONICAL_CLASSES}
    for d in detections:
        name = d["class_name"] if isinstance(d, dict) else d.class_name
        if name in counts:
            counts[name] += 1
    return counts


def _load_font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf", "Arial.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # старый Pillow
        return ImageFont.load_default()


def draw_detections(image: Image.Image, detections: list[Detection]) -> Image.Image:
    """Рисует боксы с подписью «класс confidence» поверх копии изображения."""
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    thickness = max(2, round(min(w, h) / 250))
    font = _load_font(max(14, round(min(w, h) / 40)))
    occupied = []
    for d in detections:
        color = CLASS_COLORS.get(d.class_name, (59, 130, 246))
        x1, y1, x2, y2 = d.bbox
        draw.rectangle([x1, y1, x2, y2], outline=color, width=thickness)
        label = f"{d.class_name} {d.confidence:.2f}"
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        pad = max(2, thickness)
        rect = place_label((x1, y1), (tw + 2 * pad, th + 2 * pad), (w, h), occupied)
        if rect is None:  # finite canvas: omit a label rather than overlap others
            continue
        occupied.append(rect)
        draw.rectangle(rect, fill=color)
        draw.text((rect[0] + pad, rect[1] + pad - tb[1]), label, fill=(255, 255, 255), font=font)
    return canvas


def rectangles_overlap(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def place_label(anchor, size, canvas, occupied):
    """Find the nearest nonoverlapping position; None if no space remains."""
    width, height = size
    w, h = canvas
    if width > w or height > h:
        return None
    x = min(max(0, anchor[0]), w - width)
    preferred = min(max(0, anchor[1] - height), h - height)
    # Search vertical positions first, then columns. Include occupied edges.
    ys = {0, h-height, preferred, min(max(0, anchor[1]), h-height)}
    xs = {x, 0, w-width}
    for r in occupied:
        ys.update((max(0, r[1]-height-1), min(h-height, r[3]+1)))
        xs.update((max(0, r[0]-width-1), min(w-width, r[2]+1)))
    for xx in sorted(xs, key=lambda v: abs(v-x)):
        for yy in sorted(ys, key=lambda v: abs(v-preferred)):
            r = (xx, yy, xx+width, yy+height)
            if not any(rectangles_overlap(r, old) for old in occupied):
                return r
    return None
