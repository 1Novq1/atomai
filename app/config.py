"""Централизованная конфигурация приложения (переопределяется переменными окружения)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
INFERENCE_DEFAULTS = BASE_DIR / "app" / "inference_defaults.json"


def _default_conf():
    if not INFERENCE_DEFAULTS.is_file():
        return 0.35
    value = float(json.loads(INFERENCE_DEFAULTS.read_text(encoding="utf-8"))["conf"])
    if not 0 < value < 1:
        raise ValueError("The frozen confidence must be between 0 and 1")
    return value


DEFAULT_CONF = float(os.environ["FRUIT_CONF"]) if "FRUIT_CONF" in os.environ else _default_conf()
IOU_THRESHOLD = 0.50  # matching IoU; distinct from NMS IoU below
NMS_IOU = float(os.getenv("FRUIT_IOU", "0.50"))
AP_CONF = 0.001
PREPROCESSING = "Pillow:EXIF-transpose,RGB;Ultralytics:letterbox"

# Канонические классы приложения. Индексы 0..3 совпадают с ожидаемыми
# классами кастомной модели weights/best.pt.
CANONICAL_CLASSES: tuple[str, ...] = ("apple", "banana", "pear", "orange")

CLASS_LABELS_RU: dict[str, str] = {
    "apple": "Яблоко",
    "banana": "Банан",
    "pear": "Груша",
    "orange": "Апельсин",
}

# Цвета боксов (RGB) — те же, что используются во фронтенде.
CLASS_COLORS: dict[str, tuple[int, int, int]] = {
    "apple": (220, 38, 38),
    "banana": (234, 179, 8),
    "pear": (22, 163, 74),
    "orange": (234, 88, 12),
}

# Маппинг для временной модели COCO (yolo11n.pt): id класса COCO -> наш класс.
# В COCO нет груши, поэтому pear будет всегда 0, пока не подключён best.pt.
COCO_CLASS_MAP: dict[int, str] = {47: "apple", 46: "banana", 49: "orange"}


def _parse_class_map(raw: str | None) -> dict[int, str] | None:
    """Разбирает строку вида "0:apple,1:banana,2:pear,3:orange"."""
    if not raw:
        return None
    result: dict[int, str] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        idx, _, name = part.partition(":")
        name = name.strip().lower()
        if name not in CANONICAL_CLASSES:
            raise ValueError(f"FRUIT_CLASS_MAP: неизвестный класс '{name}'")
        result[int(idx)] = name
    return result or None


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(os.getenv("FRUIT_DATA_DIR", BASE_DIR / "data")))
    weights_dir: Path = field(default_factory=lambda: Path(os.getenv("FRUIT_WEIGHTS_DIR", BASE_DIR / "weights")))
    # Явный путь к весам. Если не задан: weights/best.pt (если есть) иначе yolo11n.pt.
    weights_path: str | None = field(default_factory=lambda: os.getenv("FRUIT_WEIGHTS") or None)
    fallback_weights: str = field(default_factory=lambda: os.getenv("FRUIT_FALLBACK_WEIGHTS", "yolo11n.pt"))
    class_map_override: dict[int, str] | None = field(
        default_factory=lambda: _parse_class_map(os.getenv("FRUIT_CLASS_MAP"))
    )
    conf_threshold: float = field(default_factory=lambda: float(os.getenv("FRUIT_CONF", str(DEFAULT_CONF))))
    iou_threshold: float = field(default_factory=lambda: float(os.getenv("FRUIT_IOU", str(NMS_IOU))))
    imgsz: int = field(default_factory=lambda: int(os.getenv("FRUIT_IMGSZ", "640")))
    device: str = field(default_factory=lambda: os.getenv("FRUIT_DEVICE", "cpu"))
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("FRUIT_MAX_UPLOAD_MB", "15")))
    temp_ttl_hours: int = field(default_factory=lambda: int(os.getenv("FRUIT_TEMP_TTL_HOURS", "24")))
    preload_model: bool = field(default_factory=lambda: os.getenv("FRUIT_PRELOAD_MODEL", "1") == "1")

    def __post_init__(self):
        if not 0 < self.conf_threshold < 1 or not 0 < self.iou_threshold <= 1 or self.imgsz <= 0:
            raise ValueError("Invalid confidence, NMS IoU or image size")

    @property
    def db_path(self) -> Path:
        return self.data_dir / "app.db"

    @property
    def images_dir(self) -> Path:
        return self.data_dir / "images"

    @property
    def temp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @property
    def database_url(self) -> str:
        return f"sqlite:///{self.db_path.as_posix()}"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.images_dir, self.temp_dir, self.weights_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
