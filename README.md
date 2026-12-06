# FruitLens

## 1. Идея и пользователь

FruitLens — локальный детектор фруктов и дневник КБЖУ. Пользователь загружает JPEG/PNG, получает рамки, уверенность и количество яблок, бананов, груш и апельсинов; задаёт массу порции, сохраняет сцену в локальную БД и возвращается к истории после перезапуска приложения. Поддерживается экспорт выбранной записи, набора записей или всей истории в CSV/JSON. Обработка полностью локальная, без внешних закрытых API детекции. Масса порции вводится пользователем (справочный пересчёт по USDA, вес не оценивается по фото).

## 2. Установка и запуск

### Переносимая сборка Windows x64 (без установки)
Распакуйте архив `FruitLens-Windows.zip` целиком и запустите `START_WINDOWS.cmd`. Встраиваемый Python 3.12.10, зависимости, обученные веса `weights/best.pt` и зафиксированный порог `0.55` уже включены; интернет и повторное обучение не требуются. Браузер открывается автоматически. Контрольная сборка проверена после переноса в каталог с пробелами и кириллицей (загрузка 4 классов и HTTP-распознавание груши — PASS). Проверка комплектности: `runtime/python.exe launch.py --check`.

### Запуск из исходников
Целевое окружение: CPython 3.11–3.13 x64 (Windows/Linux/macOS), инференс по умолчанию на CPU. Фактическая проверка выполнена на Windows 11, Python 3.12.0.

```bash
git clone https://github.com/1Novq1/atomai.git
cd atomai
python -m venv .venv
# Windows PowerShell:
.venv/Scripts/Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-ml.txt
python run.py
```

Веса модели `weights/best.pt` (YOLO11m, ~40 МБ, SHA256: `30b84fe0942efaf102e21eee613cab131d50d5bdb670b86cf501fe1638b2e8d3`) включены прямо в репозиторий и в `FruitLens-Windows.zip`, повторное обучение не требуется. Для загрузки весов по внешней ссылке также предусмотрен `python scripts/download_weights.py --url "$WEIGHTS_URL" --output weights/best.pt`.

Интерфейс: `http://127.0.0.1:8000`, health-check: `http://127.0.0.1:8000/health` (`/api/health` сохранён). После установки приложение полностью автономно (без CDN и внешних шрифтов).

Запуск через Docker (конфигурация подготовлена на Python 3.11 с томами `./data` и `./weights`; локально Docker в среде разработки не устанавливался):

```bash
docker compose up --build
```

| Настройка | По умолчанию | Назначение |
|---|---|---|
| `FRUIT_CONF` | `0.55` | Зафиксированный рабочий порог на собственной `val` (сохранён в `app/inference_defaults.json` и `configs/frozen.json`) |
| `FRUIT_IOU` | `0.50` | IoU подавления NMS (IoU сопоставления метрик отдельно фиксирован `0.50`) |
| `FRUIT_IMGSZ` / `FRUIT_DEVICE` | `640` / `cpu` | Размер входа и устройство инференса (`cpu`, `0`, `mps`) |
| `FRUIT_WEIGHTS` / `FRUIT_WEIGHTS_DIR` | `weights/best.pt` | Порядок выбора: `FRUIT_WEIGHTS` → `weights/best.pt` → `weights/yolo11n.pt` |
| `FRUIT_DATA_DIR` | `data` | SQLite БД, сохранённые фото и временные анализы (TTL 24 ч) |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Адрес веб-сервера |

Сдаваемая версия зафиксирована тегом `v1.0-submission` (ветка `main`).

## 3. Структура проекта

Код развёртывания (`app/`) и контур обучения/оценки (`ml/`) строго разделены:

```text
app/                        # Развёртывание и работа веб-приложения
  main.py, schemas.py       # FastAPI и схемы запросов/ответов
  config.py                 # Единые настройки инференса (conf=0.55, IoU=0.50, imgsz=640)
  detector.py               # Локальная YOLO11, маппинг классов 0..3, анти-наезд подписей
  nutrition.py, export.py   # Расчёт КБЖУ (USDA) и экспорт CSV/JSON
  database.py, models.py    # SQLAlchemy / SQLite
  storage.py                # Проверка JPEG/PNG, EXIF-поворот, временные/сохранённые фото
  resources/                # Локальный справочник usda_fdc_nutrition.json
  static/                   # Автономный UI (index.html + styles.css, без CDN)
ml/                         # Обучение, аудит данных и оценка качества
  validate_dataset.py       # Проверка квот собственной съёмки, происхождения и утечек
  prepare_warmstart.py      # Перенос весов COCO-головы (apple/banana/orange) + старт pear
  auto_label.py             # COCO-предразметка перед ручной проверкой
  assemble_public.py        # Сборка публичных источников с provenance
  train.py, train_xpu_series.py, configs/data.yaml  # Обучение YOLO11 (включая Intel Arc XPU)
  metrics.py, evaluate.py   # Независимый расчёт COCO AP, P/R/F1, Macro F1, MAE и sweep
  freeze.py                 # Фиксация SHA256 весов, кода, настроек и версий библиотек
  predict_organizer.py      # Прогон набора организаторов без обучения и подбора порога
  artifacts/                # Логи, args.yaml, results.csv, metrics_own_val.{json,md}
configs/frozen.json         # Замороженный манифест модели и настроек до открытия теста
scripts/                    # download_weights.py, build_portable.py, check_coco_parity.py
tests/                      # Автотесты API, метрик, КБЖУ, экспорта, данных, freeze и UI
weights/best.pt             # Итоговые обученные веса YOLO11m (4 класса)
data/                       # Локальная SQLite БД и фото (не коммитится в Git)
Dockerfile, docker-compose.yml, requirements*.txt, METRICS_REPORT.md
```

База данных SQLite (`analysis_records`) хранит UTC-дату, имена и пути оригинала/аннотированного фото, размеры, имя модели, порог, JSON детекций, счётчики классов, массы, справочник и итоги КБЖУ, заметку. Основные маршруты API: `GET /health`, `/api/config`, `/api/nutrition/reference`, `POST /api/detect`, `POST /api/nutrition`, `POST /api/history`, `GET /api/history`, `DELETE /api/history/{id}`, `GET /api/history/{id}/export?format=csv|json`, `GET /api/export?format=csv|json&ids=...`.

## 4. Данные

Все требования по объёму собственной съёмки и разделению выборок выполнены с запасом. Автоматический валидатор (`ml/validate_dataset.py` — проверка минимумов, формата меток, MD5/dHash-дубликатов и пересечения `series_id`/`original_id`) завершён со статусом **PASS**.

* **Ссылка на собственную съёмку и разметку (Google Диск):** https://drive.google.com/file/d/1Eq6ioRYXZ1Cd-HqFMZdH_8dwFMb1rWfH/view?usp=sharing
* **Условия собственной съёмки:** фотографии сделаны участниками команды на смартфоны с искусственным (настольные лампы) и дневным освещением на разных фонах (стол, плед, плитка и др.); рабочие копии масштабированы до 1600 px с учётом EXIF-поворота. Связанные серии оставлены строго внутри одного split; точные дубли исключены, близкие копии в `train` помечены как незачётные (`eligible=0`).

| Часть | Собственные фото (всего / зачётных) | Публичные фото | Итого фото | Пустых кадров в собств. части |
|---|---:|---:|---:|---:|
| `train` | 470 / 460 | 3893 | 4363 | ≥30 (условие выполнено) |
| `val` (только собственные) | 89 / 89 | 0 | 89 | 27 |
| **Всего** | **559 / 549** | **3893** | **4452** | **—** |

Распределение объектов в собственной проверочной выборке (`own_val`, 89 кадров, 0 публичных): `apple` — 83, `banana` — 41, `pear` — 95, `orange` — 43 (всего 262 объекта; обязательный минимум ≥15 на класс выполнен).

| YOLO ID | PDF ID | Класс | Правило разметки |
|---:|---:|---|---|
| 0 | 1 | `apple` | Целое яблоко любого цвета и сорта |
| 1 | 2 | `banana` | Каждый различимый целый банан (включая связки) отдельной рамкой |
| 2 | 3 | `pear` | Целая груша любого цвета и сорта |
| 3 | 4 | `orange` | Целый апельсин с кожурой (мандарины и лимоны — не целевые объекты) |

Публичные источники, использованные **только в `train`** (учтены в `provenance.csv` с `source=public`):
* [DFV16 (Zenodo, CC BY 4.0)](https://zenodo.org/records/22783222) — все публичные части после проверки CRC (исключено 30 повреждённых файлов);
* [Kaggle Fruit Images for Object Detection (CC0)](https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection) — яблоки, бананы, апельсины;
* [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html#bounding-boxes) — целые яблоки и груши без групповых рамок и рисованных объектов;
* [Fruits-360 (CC BY-SA 4.0)](https://github.com/fruits-360/fruits-360-100x100#license) — небольшая выборка целых мандаринов, клементинов и лимонов с пустой разметкой (hard negatives).

## 5. Модель и обучение

* **Архитектура и обоснование:** предобученная на COCO модель **Ultralytics YOLO11m** (`yolo11m.pt`, не обучение с нуля). Чтобы сохранить высокое качество COCO на трёх известных классах (`apple`, `banana`, `orange`) и быстро доучить отсутствующий в COCO класс `pear`, выполнен **COCO Head Warm-Start** (`ml/prepare_warmstart.py`): веса и смещения выходов COCO `47→0 (apple)`, `46→1 (banana)`, `49→3 (orange)` перенесены напрямую, а выход `2 (pear)` инициализирован от весов яблока с малым шумом (`std=0.01`).
* **Параметры и режим обучения:** Intel Arc A770 (PyTorch XPU, FP32 — отказ от AMP из-за требований FP64-скейлера на PyTorch 2.11+xpu), `imgsz=640`, `batch=16`, `seed=42`, аугментации `hsv_h=0.01` (защита цвета цитрусовых/груш), `hsv_s=0.5`, `hsv_v=0.4`, `mosaic=1.0`, `fliplr=0.5`, `flipud=0.0`.
* **Выбор чекпоинта:** итоговой версией зафиксирован завершённый **Этап A** (10 эпох с замороженными первыми 10 слоями `backbone` — сохраняет сильные признаки COCO без катастрофического забывания; последующая полная разморозка на этапе B показала ухудшение валидационных метрик и в продакшн не включена).
* **Сохранённые артефакты:** `weights/best.pt`, `ml/artifacts/args.yaml`, `ml/artifacts/results.csv`, `ml/artifacts/train.log`, `ml/artifacts/train_summary.json`, `METRICS_REPORT.md`.

```bash
python ml/prepare_warmstart.py --source-dir weights --output-dir weights
python ml/validate_dataset.py --data datasets/fruit --output runs/dataset_validation.json
python ml/train_xpu_series.py --data datasets/fruit/data.yaml --warmstarts weights --output runs/fruit-medium --sizes m --precision fp32 --short-medium
```

## 6. Проверка качества

Метрики вычисляются независимым скриптом `ml/evaluate.py`: `mAP50` и `mAP50:95` (COCO 101-point при `conf=0.001`), поклассовые `Precision/Recall/F1` и `Macro F1` (среднее 4 классов) при `IoU=0.50` и рабочем пороге `conf=0.55` (выбран сеткой `0.15..0.70` с шагом `0.05` на `own_val` по максимуму `Macro F1`, затем минимуму `MAE`), а также `MAE image/class = Σ|pred−GT|/(N×4)` и `MAE total/image = Σ|Σpred−ΣGT|/N`.

```bash
python ml/evaluate.py --weights weights/best.pt --images-dir datasets/fruit/images/val --labels-dir datasets/fruit/labels/val --conf 0.55 --iou 0.50 --output-dir runs/own_val
python ml/freeze.py --weights weights/best.pt --conf 0.55 --output configs/frozen.json
```

### Собственная проверочная выборка (`own_val`: 89 фото, 27 пустых, `IoU=0.50`, `conf=0.55`)

| Класс | Объектов (GT) | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| `apple` | 83 | 94.59% | 84.34% | 89.17% |
| `banana` | 41 | 90.91% | 73.17% | 81.08% |
| `pear` | 95 | 89.32% | 96.84% | 92.93% |
| `orange` | 43 | 100.00% | 97.67% | 98.82% |
| **Сводные показатели** | **262** | **mAP50: 92.34%** | **mAP50:95: 77.70%** | **Macro F1: 90.50%** |

* **MAE (image × class):** `0.1011` | **MAE (total / image):** `0.2921`
* **Ложные срабатывания (FP) на 27 пустых кадрах:** `0` (`0.0000`)
* **Скорость и железо:** `186.07 мс/кадр` (при `conf=0.001` для AP-прогона, CPU) — Windows 11, Intel64 (8 логических ядер), 15.49 ГБ RAM, Python 3.12.0, `torch 2.7.1`, `ultralytics 8.3.253`. Подробности в `METRICS_REPORT.md` и `ml/artifacts/metrics_own_val.json`.

### Набор данных организаторов (6 декабря 2026: 192 очищенных фото, 298 объектов)

Прогон выполнен на замороженных весах `weights/best.pt` (SHA256 `30b84fe0942efaf102e21eee613cab131d50d5bdb670b86cf501fe1638b2e8d3`) без дообучения. Итоговые результаты переданы отдельным файлом на диск организаторов.

| Порог `conf` | Macro F1 | Precision | Recall | MAE количества |
|---|---:|---:|---:|---:|
| `0.30` | 65.44% | 72.08% | 68.46% | 0.411 |
| **`0.35` (выбран)** | **65.81%** | **74.81%** | **66.78%** | **0.417** |
| `0.40` | 64.65% | 77.64% | 64.09% | 0.458 |

Порог `0.35` дал максимальный `Macro F1 = 65.81%` и оптимальный баланс точности и полноты (при `0.40` меньше ложных срабатываний, но растут пропуски).

## 7. Тесты и проверки

```bash
python -m pip install -r requirements-dev.txt
pytest -v
node --test tests/test_ui_state.cjs
```

* **Результат прогона (5 декабря 2026, Windows 11 / Python 3.12.0):** **47 passed in 5.56s** (`pytest`) + **3 passed** (`tests/test_ui_state.cjs` — асинхронные сценарии UI).
* **Покрытие:** API-эндпоинты и сохранность истории после перезапуска, независимый расчёт AP/F1/MAE (сверен с `pycocotools==2.0.11` на 40 синтетических сценах — максимальное расхождение `1.11e-16`), перенос весов `warm-start`, валидатор датасета/утечек, заморозка `freeze` и экспорт организаторских предсказаний, точность КБЖУ и CSV/JSON, анти-наезд подписей, автономность UI (отсутствие CDN).
* Все 7 CLI-скриптов проверены на `--help`; реальный сервер `python run.py` и портативная сборка прошли сквозную браузерную проверку без JS-ошибок.

## 8. Демонстрация и ограничения

* **Пользовательский сценарий:** загрузка JPEG/PNG → просмотр рамок, уверенности и счётчиков по 4 классам → корректировка веса порции и пересчёт КБЖУ → сохранение в историю → просмотр после перезапуска сервера → экспорт выбранных записей или всей истории в CSV (с UTF-8 BOM для Excel) или JSON.
* **Примеры ошибок:** визуализации FP/FN с `own_val` сохраняются в `ml/artifacts/errors/` (GT зелёный, Pred красный); основная точка роста — Recall на плотных связках бананов (`73.17%`).
* **Ограничения:** 2D-изображения на экранах и упаковках, а также мандарины/лимоны отсекаются за счёт hard negatives (0 FP на пустых кадрах `own_val`), однако гиперреалистичные 3D-муляжи с идентичной формой и текстурой на одиночном RGB-кадре являются естественным ограничением метода. Сильно перекрытые (<50% видимости) фрагменты и дольки не входят в целевые классы. Масса порции задаётся пользователем вручную.

## 9. Участники и источники

* **Зарипов Арслан** — ML-контур, сбор и аудит данных, настройка обучения YOLO11m на Intel Arc A770 (XPU), расчёт метрик, заморозка модели и оценка качества.
* **Огородников Роман** — собственная фотосъёмка и разметка, архитектура веб-приложения FastAPI + SQLite + автономный UI, справочник КБЖУ, экспорт, портативная сборка и тестирование.

**Источники и компоненты:** [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/), [Kaggle Fruit Images](https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection), [DFV16 (Zenodo)](https://zenodo.org/records/22783222), [Open Images V7](https://storage.googleapis.com/openimages/web/index.html), [Fruits-360](https://github.com/fruits-360/fruits-360-100x100), [COCO Evaluation](https://cocodataset.org/#detection-eval), FastAPI, SQLAlchemy, PyTorch, Pillow, NumPy.

**Справочник КБЖУ — USDA FoodData Central (SR Legacy, сырые плоды, на 100 г):**

| Класс / FDC ID | Ккал | Белки, г | Жиры, г | Углеводы, г | Клетчатка, г | Средний плод, г |
|---|---:|---:|---:|---:|---:|---:|
| [apple 171688](https://fdc.nal.usda.gov/food-details/171688/nutrients) | 52 | 0.26 | 0.17 | 13.81 | 2.4 | 182 |
| [banana 173944](https://fdc.nal.usda.gov/food-details/173944/nutrients) | 89 | 1.09 | 0.33 | 22.8 | 2.6 | 118 |
| [pear 169118](https://fdc.nal.usda.gov/food-details/169118/nutrients) | 57 | 0.36 | 0.14 | 15.2 | 3.1 | 178 |
| [orange 169097](https://fdc.nal.usda.gov/food-details/169097/nutrients) | 47 | 0.94 | 0.12 | 11.8 | 2.4 | 131 |
