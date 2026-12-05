"""Файловое хранилище: временные результаты анализа и сохранённые изображения."""
from __future__ import annotations

import io
import json
import shutil
import time
import uuid
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import Settings

ALLOWED_FORMATS = {"JPEG": ".jpg", "PNG": ".png"}


class ImageValidationError(ValueError):
    pass


def load_image(raw: bytes, max_mb: int) -> tuple[Image.Image, str]:
    """Проверяет, что это реальный JPEG/PNG, и возвращает (RGB-изображение, расширение)."""
    if not raw:
        raise ImageValidationError("Пустой файл")
    if len(raw) > max_mb * 1024 * 1024:
        raise ImageValidationError(f"Файл больше {max_mb} МБ")
    try:
        with Image.open(io.BytesIO(raw)) as probe:
            fmt = probe.format
            probe.verify()
        img = Image.open(io.BytesIO(raw))
        img.load()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError("Файл не является корректным изображением") from exc
    if fmt not in ALLOWED_FORMATS:
        raise ImageValidationError(f"Поддерживаются только JPEG и PNG (получен {fmt})")
    img = ImageOps.exif_transpose(img)  # учитываем поворот с камеры телефона
    return img.convert("RGB"), ALLOWED_FORMATS[fmt]


class Storage:
    def __init__(self, settings: Settings):
        self.s = settings

    # ---------- временные результаты ----------
    def new_temp(self) -> tuple[str, Path]:
        analysis_id = uuid.uuid4().hex
        path = self.s.temp_dir / analysis_id
        path.mkdir(parents=True, exist_ok=False)
        return analysis_id, path

    def temp_path(self, analysis_id: str) -> Path | None:
        if len(analysis_id) != 32 or any(c not in "0123456789abcdef" for c in analysis_id):
            return None
        p = self.s.temp_dir / analysis_id
        return p if p.is_dir() else None

    def write_temp(self, folder: Path, raw: bytes, ext: str, annotated: Image.Image, meta: dict) -> None:
        (folder / f"original{ext}").write_bytes(raw)
        annotated.save(folder / "annotated.jpg", "JPEG", quality=90)
        (folder / "result.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    @staticmethod
    def read_meta(folder: Path) -> dict:
        return json.loads((folder / "result.json").read_text(encoding="utf-8"))

    @staticmethod
    def temp_file(folder: Path, kind: str) -> Path | None:
        if kind == "annotated":
            p = folder / "annotated.jpg"
            return p if p.exists() else None
        for ext in ALLOWED_FORMATS.values():
            p = folder / f"original{ext}"
            if p.exists():
                return p
        return None

    def cleanup_temp(self) -> int:
        ttl = self.s.temp_ttl_hours * 3600
        now = time.time()
        removed = 0
        for d in self.s.temp_dir.iterdir() if self.s.temp_dir.exists() else []:
            if d.is_dir() and now - d.stat().st_mtime > ttl:
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
        return removed

    # ---------- постоянное хранение ----------
    def persist(self, folder: Path, record_id: int, stamp: str) -> tuple[str, str]:
        """Копирует файлы из temp в data/images/ и возвращает пути относительно data/."""
        original = self.temp_file(folder, "original")
        annotated = self.temp_file(folder, "annotated")
        if not original or not annotated:
            raise FileNotFoundError("Файлы анализа не найдены")
        base = f"{stamp}_{record_id:06d}"
        orig_dst = self.s.images_dir / f"{base}_original{original.suffix}"
        ann_dst = self.s.images_dir / f"{base}_annotated.jpg"
        shutil.copy2(original, orig_dst)
        shutil.copy2(annotated, ann_dst)
        return (orig_dst.relative_to(self.s.data_dir).as_posix(),
                ann_dst.relative_to(self.s.data_dir).as_posix())

    def resolve(self, rel_path: str) -> Path | None:
        p = (self.s.data_dir / rel_path).resolve()
        if self.s.images_dir.resolve() not in p.parents or not p.exists():
            return None
        return p

    def delete(self, *rel_paths: str) -> None:
        for rel in rel_paths:
            p = self.resolve(rel)
            if p:
                p.unlink(missing_ok=True)

    def remove_temp(self, folder: Path) -> None:
        shutil.rmtree(folder, ignore_errors=True)
