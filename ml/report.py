"""Write a Russian quality report from the dataset audit and completed own evaluation."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

LABELS = dict(apple="Яблоко", banana="Банан", pear="Груша", orange="Апельсин")


def render(audit, provenance, metrics=None):
    counts = Counter((row["split"], row["source"]) for row in provenance)
    if metrics is not None and (metrics.get("split") != "own_holdout" or metrics.get("ap_conf") != 0.001
                                or metrics.get("matching_iou") != 0.5):
        raise ValueError("Expected independent own-holdout evaluation with AP conf=0.001 and matching IoU=0.50")
    expected = audit["stats"]["val"]["own"]["photos"]
    if metrics is not None and metrics.get("images") != expected:
        raise ValueError("Evaluation image count differs from the audited own holdout")

    def number(value, percent=False):
        if value is None:
            return "Ожидается оценка"
        return f"{value * 100:.2f}%" if percent else f"{value:.4f}"

    values = metrics or {}
    lines = ["# Отчёт о качестве FruitLens", "",
             "Модель YOLO11m. Обучение выполняется на Intel Arc A770 в FP32, размер входа 640 px, seed 42.", "",
             "## Статус", "",
             "Независимая оценка завершена." if metrics else "Обучение продолжается. Итоговые показатели ожидают независимой оценки лучшего чекпоинта.", "",
             "## Данные", "", "| Часть | Собственные фото | Публичные фото | Всего |",
             "|---|---:|---:|---:|"]
    for split, title in (("train", "Обучение"), ("val", "Проверка")):
        own, public = counts[split, "own"], counts[split, "public"]
        lines.append(f"| {title} | {own} | {public} | {own + public} |")
    lines += ["", f"Зачётных собственных кадров для обучения — {audit['stats']['train']['own']['photos']}. "
              f"Для проверки — {expected}, включая {audit['stats']['val']['own']['empty']} кадров без целевых объектов.",
              f"Валидатор происхождения, меток и утечек — {'PASS' if audit['pass'] else 'FAIL'}.", "",
              "Связанные серии остаются в одной части. Точные дубли исключены из подсчёта. "
              "Близкие копии в обучении помечены как незачётные. Рабочие копии собственных снимков уменьшены до 1600 px.", "",
              "Публичные источники — DFV16, Open Images V7, Kaggle Fruit Images for Object Detection и небольшой набор "
              "отрицательных кадров цитрусовых Fruits-360. Из DFV16 исключены 30 повреждённых изображений. "
              "Остальные файлы проверены при чтении по CRC архива. Все публичные части используются для обучения.", "",
              "## Условия оценки", "",
              "Проверка выполняется на собственной отложенной выборке. Порог сопоставления рамок IoU равен 0,50. "
              "Рабочий порог выбирается среди 0,15…0,70 с шагом 0,05 по максимуму Macro F1, затем минимуму MAE.", "",
              "mAP50 и mAP50:95 рассчитываются отдельно при conf=0,001, по 101 точке recall. "
              "Для mAP50:95 используются IoU от 0,50 до 0,95 с шагом 0,05. NMS IoU задаётся отдельно.", "",
              "Macro F1 — среднее F1 четырёх классов. MAE по парам изображение–класс — "
              "сумма абсолютных ошибок количества, делённая на число изображений × 4. "
              "MAE общего количества — средняя абсолютная ошибка суммарного числа фруктов на кадре.", "",
              "## Результаты на собственной выборке", "", "| Показатель | Значение |", "|---|---:|"]
    for title, key, percent in (("mAP50", "mAP50", True), ("mAP50:95", "mAP50:95", True),
                                ("Macro F1", "macro_f1", True), ("MAE по изображению и классу", "mae_per_image_class", False),
                                ("MAE общего количества", "mae_total_per_image", False), ("Рабочий conf", "conf", False)):
        lines.append(f"| {title} | {number(values.get(key), percent)} |")
    lines += ["", "| Класс | Объектов в проверке | Precision | Recall | F1 |", "|---|---:|---:|---:|---:|"]
    for name, title in LABELS.items():
        row = values.get("per_class", {}).get(name, {})
        scores = " | ".join(number(row.get(key), True) for key in ("precision", "recall", "f1"))
        lines.append(f"| {title} | {audit['stats']['val']['own']['instances'][name]} | {scores} |")
    lines += ["", "## Ошибки и воспроизводимость", "",
              f"Ложных объектов на пустых кадрах — {number(values.get('empty_false_positives'))}.",
              f"Среднее время инференса при низком пороге AP, мс — {number(values.get('mean_inference_ms'))}.",
              f"SHA256 весов — {values.get('weights_sha256', 'ожидается финальный чекпоинт')}.", "",
              "Примеры пропущенных и лишних объектов сохраняются в `ml/artifacts/errors/`. "
              "Время оценивается вместе с устройством, версиями библиотек и preprocessing из JSON-отчёта.", "",
              "## Набор организаторов", "",
              "Оценка ожидает организаторские изображения и эталонную разметку. "
              "Перед прогоном фиксируются веса, порог и preprocessing. Рабочие предсказания и предсказания для AP сохраняются отдельно.", ""]
    if metrics:
        lines += ["## Окружение и параметры", "", "```json",
                  json.dumps({"hardware": values.get("hardware"), "inference": values.get("inference")}, ensure_ascii=False, indent=2), "```", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--metrics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    audit = json.loads(args.audit.read_text(encoding="utf-8-sig"))
    with args.manifest.open(encoding="utf-8-sig", newline="") as stream:
        provenance = list(csv.DictReader(stream))
    metrics = json.loads(args.metrics.read_text(encoding="utf-8-sig")) if args.metrics else None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render(audit, provenance, metrics), encoding="utf-8")


if __name__ == "__main__":
    main()
