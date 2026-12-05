# FruitLens

## 1. Идея и пользователь

FruitLens — локальный детектор фруктов и дневник КБЖУ. Пользователь загружает JPEG/PNG, видит рамки, уверенность и количество яблок, бананов, груш и апельсинов; задаёт массу порции, сохраняет сцену и возвращается к истории после перезапуска. Можно выгрузить запись, выбранные записи или всю историю в CSV/JSON. Фото обрабатываются на компьютере пользователя, без закрытых API детекции. Изменение веса порции пересчитывает справочные значения; масса не определяется по фотографии.

## 2. Установка и запуск

Для переноса готовой Windows x64 версии распакуйте архив `FruitLens-Windows.zip` целиком и запустите **START_WINDOWS.cmd**. Python, библиотеки, CPU-модель и выбранный порог включены; после распаковки интернет и повторное обучение не нужны. Браузер открывается автоматически, при занятом порте выбирается свободный. Для переноса истории закройте приложение и скопируйте всю папку вместе с `data`. Работа внутри ZIP не поддерживается. Контрольная сборка проверена после переноса в другой каталог с пробелами и кириллицей: загрузка всех четырёх классов и HTTP-распознавание груши — PASS.

Сборка использует официальный [встраиваемый Python 3.12.10](https://www.python.org/ftp/python/3.12.10/) и копии установленных зависимостей с проверкой pins. `scripts/build_portable.py` формирует папку/ZIP, `portable.json` сохраняет SHA256 весов, порог, версии пакетов и исходный коммит. `runtime/python.exe launch.py --check` проверяет комплектность и CPU-инференс. Исходная установка для разработчиков приведена ниже.

Целевое окружение: обычный CPython 3.11–3.13 x64, Windows/Linux/macOS, CPU по умолчанию. Версии прямых зависимостей фиксированы в `requirements*.txt`. Фактический локальный прогон: Windows, Python 3.12.0. Для Windows 3.11/3.13 проверены совместимые wheels всех 24 прямых pins и pydantic-core; предусмотрена матрица CI. Наличие пакетов не заменяет исполнение тестов на этих интерпретаторах. Python 3.14 и free-threaded сборки не заявляются.

```bash
git clone https://github.com/Xxxkat10xxX/testrepo.git
cd testrepo
python -m venv .venv
# Windows PowerShell:
.venv/Scripts/Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements-ml.txt
python -m pip install -r requirements-dev.txt
# Задать WEIGHTS_URL на опубликованный командой best.pt или:
python scripts/download_weights.py --url "$WEIGHTS_URL" --output weights/best.pt
# Google Drive: python scripts/download_weights.py --drive-id DRIVE_FILE_ID
# Для контроля файла добавить --sha256 EXPECTED_SHA256.
python run.py
```

Интерфейс: [localhost:8000](http://127.0.0.1:8000), health: [/health](http://127.0.0.1:8000/health). `/api/health` сохранён. Статус `ok` означает доступность сервера; `model.loaded` отдельно показывает загрузку модели. Без весов UI и история работают, детекция выдаёт явную ошибку. Веса не скачиваются автоматически при старте или детекции. Установка библиотек и явная загрузка весов требуют сети; после подготовки приложение автономно. Swagger использует стандартные внешние ресурсы FastAPI и не является пользовательским UI; офлайн JSON-схема доступна по `/openapi.json`.

Порядок выбора весов сохранён: `FRUIT_WEIGHTS` → `weights/best.pt` → локальный `weights/yolo11n.pt`. COCO fallback не распознаёт груши и не подходит для итоговой оценки. Готовые веса включены в переносимый архив `FruitLens-Windows.zip`; для запуска из исходников скопируйте из него `weights/best.pt`. SHA256: `30b84fe0942efaf102e21eee613cab131d50d5bdb670b86cf501fe1638b2e8d3`. Повторное обучение не требуется.

```bash
docker compose up --build
```

Контейнер использует Python 3.11, сохраняет `./data` и монтирует `./weights` для чтения. До старта положите веса в `weights/`. Docker в текущей среде отсутствует: конфигурация подготовлена, сборка здесь не подтверждена.

| Настройка | По умолчанию | Назначение |
|---|---|---|
| FRUIT_CONF | 0.55 | Порог выбран на собственной val и сохранён в app/inference_defaults.json |
| FRUIT_IOU | 0.50 | IoU подавления NMS; IoU сопоставления метрик отдельно фиксирован 0.50 |
| FRUIT_IMGSZ / FRUIT_DEVICE | 640 / cpu | Размер входа и устройство (`cpu`, `0`, `mps`) |
| FRUIT_WEIGHTS / FRUIT_WEIGHTS_DIR | не задан / weights | Путь к файлу / каталог весов |
| FRUIT_CLASS_MAP | не задан | Совместимый override веб-модели; оценка требует строгого порядка 0–3 |
| FRUIT_DATA_DIR | data | SQLite, фото, временные анализы |
| FRUIT_MAX_UPLOAD_MB / FRUIT_TEMP_TTL_HOURS | 15 / 24 | Лимит загрузки / срок хранения несохранённых анализов |
| FRUIT_PRELOAD_MODEL | 1 | Фоновая загрузка существующего локального файла |
| HOST / PORT | 127.0.0.1 / 8000 | Адрес сервера |

Текущая рабочая ветка: `codex/yolo11-xpu`, база MVP `c9589f192d4a01ce09a07c5e4ed375f3b191557d`. Переносимый срез `fruitlens-portable-a-20261205` использует проверенные веса этапа A (10 эпох). Этап B продолжает отдельное обучение до20:15 МСК и в этот срез не включён. До открытия организаторского набора сохраните `configs/frozen.json`, внесите в этот раздел реальный SHA/тег сдачи и доступные ссылки на веса/данные. Рекомендуемый тег `atomai-submission` создаётся только после собственной проверки. Не указывайте его как существующий до создания. Срок сдачи ссылки в PDF: 5 декабря 2026, 21:00; презентации: 6 декабря, 10:00 (часовой пояс уточняется у организаторов). Ограничение «после прогона один коммит только README.md» взято из дополнительного ТЗ; в PDF указана обязательная фиксация модели и настроек до открытия набора.

## 3. Структура проекта

```text
app/
  main.py, schemas.py       FastAPI и совместимые схемы запросов/ответов
  config.py                 DEFAULT_CONF, matching IoU, NMS, размер, устройство
  detector.py               локальная YOLO11, маппинг, размещение подписей
  nutrition.py, export.py   расчёт КБЖУ и CSV/JSON
  database.py, models.py    SQLAlchemy / SQLite
  storage.py                JPEG/PNG, EXIF, RGB, временные/сохранённые фото
  resources/                локальный справочник USDA
  static/                   index.html + styles.css; без CDN и сетевых шрифтов
ml/
  validate_dataset.py       собственные минимумы, происхождение, утечки
  auto_label.py             COCO-предразметка, затем обязательная ручная проверка
  train.py, configs/        воспроизводимое дообучение и data.yaml
  metrics.py, evaluate.py   независимые AP и метрики рабочей точки
  freeze.py                 веса SHA256, конфигурация, код, версии библиотек
  predict_organizer.py      прогон без обучения и подбора порога
scripts/download_weights.py
tests/                     API, метрики, КБЖУ, экспорт, данные, подписи, freeze
data/                      app.db, images/, tmp/ (локальные, не в Git)
weights/                   best.pt и/или COCO fallback (отдельная загрузка)
datasets/fruit/             собственные/публичные данные и provenance.csv
runs/                      отчёты, обучение, предсказания (не в Git)
Dockerfile, docker-compose.yml, requirements*.txt, .github/workflows/tests.yml
```

SQLite `analysis_records`: id, UTC-дата, имя и пути оригинала/разметки, размер изображения, веса и порог; JSON детекций, counts, массы и справочник КБЖУ; итоговые значения КБЖУ и заметка. Изображения лежат в `data/images`, несохранённые анализы — в `data/tmp/<id>` до 24 часов. Схема существующей БД и API сохранены; новые поля источника CSV и клетчатки добавлены без удаления прежних.

API: `GET /api/config`, `/api/health`, `/api/nutrition/reference`; `POST /api/detect` (multipart `file`, необязательный `conf`), `POST /api/nutrition`, `POST /api/history`; `GET /api/history`, `/api/history/{id}`, `/api/analysis/{id}/{original|annotated}`, `/api/history/{id}/image/{original|annotated}`; `DELETE /api/history/{id}`; `GET /api/history/{id}/export?format=csv|json`, `/api/export?format=csv|json&ids=1,2`. Экспорт JSON сохраняет прежнюю структуру `records/count`.

## 4. Данные

Данные ещё не загружены. Упомянутые 220 фотографий — ожидаемый материал команды, не подтверждённый объём. Публичные картинки никогда не учитываются в обязательных минимумах собственной съёмки.

| Часть собственной съёмки | Фото фактически | С объектами | Пустые | apple / banana / pear / orange |
|---|---:|---:|---:|---|
| train | не загружены | не подсчитаны | минимум 30 | минимум по 40 |
| val | не загружены | не подсчитаны | минимум 10 | минимум по 15 |
| Всего | минимум 200 | минимум 160 | минимум 40 | минимум по 60 |

Требуются минимум 150 train и 50 val собственных зачётных фото; 200 фото с ровно 40 пустыми удовлетворяют минимальным 160 непустым. При 220 фото распределение нужно проверить заново: например, 180 непустых и 40 пустых подходит, 150 непустых и 70 пустых не подходит.

| Публичный источник | Использованные фото / split | Статус |
|---|---|---|
| Kaggle mbkinaci/fruit-images-for-object-detection | ещё не добавлены | apple, banana, orange; груш в стартовом наборе нет |
| Open Images v7 | ещё не добавлены | выбирать только подходящие целые фрукты, проверить условия использования |

Структура: `images/train`, `images/val`, `labels/train`, `labels/val`. Для каждого изображения обязателен одноимённый `.txt`, в том числе **пустой** файл для отрицательного кадра. Метки YOLO: `class_id cx cy width height`, нормированные в [0,1], ровно пять столбцов. Координаты размечаются на изображении **после EXIF-поворота**.

| YOLO / API ID | PDF ID | Класс | Правило |
|---:|---:|---|---|
| 0 | 1 | apple | целое яблоко любого цвета/сорта |
| 1 | 2 | banana | каждый различимый целый банан отдельно |
| 2 | 3 | pear | целая груша любого цвета/сорта |
| 3 | 4 | orange | целый апельсин с кожурой; не мандарин и не лимон |

Рамка по крайним видимым точкам, обрезанные объекты ограничиваются краем кадра. Фрукты на экранах/упаковках — hard negatives, не целевые объекты. Собственные фотографии сделаны на телефон с освещением настольными лампами; фоны — стол, плед и плитка. Связанные серии и преобразованные копии остаются в одном split; соседние почти одинаковые кадры/аугментации не считаются новыми зачётными снимками.

Обязательный `datasets/fruit/provenance.csv` (пути от корня датасета):

```csv
image,split,source,series_id,original_id,eligible
images/train/photo001.jpg,train,own,session01-scene01,original001,1
images/val/photo201.jpg,val,own,session02-scene05,original201,1
images/train/public001.jpg,train,public,kaggle-source01,kaggle001,0
```

`source=own/public`; `eligible=1` только для настоящего самостоятельного зачётного кадра, `0` для преобразованных/почти одинаковых копий. `series_id` объединяет связанную серию; `original_id` объединяет варианты одного оригинала. Валидатор проверяет все минимумы, метки, изображения, MD5, перцептивный dHash и пересечение series/original между частями; печатает отдельные own/public/unknown counts и сохраняет JSON. Перцептивное совпадение консервативно даёт FAIL до разрешения утечки: сам хеш не доказывает дубликат или право собственности. Он не заменяет ручной аудит серий и происхождения.

```bash
python ml/validate_dataset.py --data datasets/fruit --output runs/dataset_validation.json
python ml/auto_label.py --images-dir datasets/raw --model yolo11x.pt --conf 0.25 --output-dir runs/prelabels
```

COCO-предразметка: 47→0 apple, 46→1 banana, 49→3 orange. Груши добавляются вручную; все боксы проверяются, экранные изображения и неверные цитрусовые удаляются из меток. Предразметка не перезаписывает существующие файлы. После ручной проверки перенести `.txt` в `labels/<split>` и заполнить provenance.

## 5. Модель и обучение

Для итогового запуска выбрана YOLO11m: обучение на Intel Arc A770 в FP32, инференс приложения на CPU. `ml/train.py` сначала проверяет собственные минимумы и утечки, затем обучает. Полный запуск использует 4452 фото: 4363 train (3893 public и 470 own, из них 460 зачётных) и 89 own val, включая 27 пустых. Аудит данных — PASS. В собственной val: apple 83, banana 41, pear 95, orange 43 объекта. В переносимую версию установлен завершённый этап A; независимая CPU-проверка на89 фото выполнена. Этап B не подменяет эти результаты до отдельного сравнения.

```bash
python ml/train_xpu_series.py --data datasets/fruit/data.yaml --warmstarts weights --output runs/fruit-medium --sizes m --precision fp32 --short-medium
```

Настройки: `hsv_h=0.01`, `hsv_s=0.5`, `hsv_v=0.4`, `mosaic=1.0`, `close_mosaic=10`, `fliplr=0.5`, `flipud=0.0`, `deterministic=True`. Seed фиксирует генераторы, но побитовая повторяемость на другом железе/других библиотеках не гарантируется. Относительный `path` data.yaml разрешается относительно самого YAML; train/val обязаны совпадать с проверенными каталогами. Результат: `runs/train/fruitlens/weights/best.pt`, `args.yaml`, `results.csv`, `data.resolved.yaml`, `dataset_validation.json`, `train_summary.json` с SHA256 и характеристиками окружения. Скрипт не подменяет рабочие веса молча.

### YOLO11m на Intel Arc A770

Запускайте команды из существующего окружения с PyTorch XPU и Ultralytics с поддержкой `xpu:0`. Команда `prepare_warmstart.py` переносит выходы COCO для яблока, банана и апельсина; для обучения используется только результат `warmstart_m_4cls.pt`. Стартовая груша инициализируется из весов яблока с шумом `std=0.01`. Этап A — 10 эпох с замороженными первыми 10 слоями; этап B — до 35 эпох, `patience=12`, вся сеть разморожена. Размер входа 640, batch 16, seed 42. Отдельная диагностическая эпоха не считается итоговым результатом.

```powershell
python ml/prepare_warmstart.py --source-dir weights --output-dir weights
python ml/xpu_smoke.py --weights weights/warmstart_m_4cls.pt --output runs/xpu-smoke --no-amp
python ml/assemble_public.py --dfv16 sources/dfv16-yolo.zip --kaggle sources/kaggle-fruit.zip --output datasets/fruit
python ml/validate_dataset.py --data datasets/fruit --output runs/dataset_validation.json
python ml/train_xpu_series.py --data datasets/fruit/data.yaml --warmstarts weights --output runs/fruit-medium --sizes m --precision fp32 --short-medium
```

Чтобы использовать все публичные части DFV16 для обучения, добавьте `--dfv16-splits train val valid test`. Исходная часть сохраняется в `source_ref` файла provenance. В выходном наборе эти изображения относятся к `train` и имеют `source=public`. Собственный проверочный набор добавляется отдельно.

Для согласованного запуска только Medium передайте `--sizes m --precision fp32` в `ml/train_xpu_series.py`. Проверка одной эпохи, этапы A/B и итоговая оценка выполняются для YOLO11m.

Для текущего запуска длительность будущих этапов можно задать в `<output>/schedule.json`. Например, `{"yolo11m_b":{"epochs":35,"patience":12}}` применяется при запуске этапа B и записывается в его журнал и итоговые параметры. Явные аргументы `--epochs` и `--patience` имеют приоритет.

Для текущего запуска дополнительно установлен крайний срок 5 декабря 2026, 20:15 МСК (`--deadline-utc 2026-12-05T17:15:00+00:00`). На Ultralytics 8.4 обучение останавливается между батчами за минуту до срока, затем штатно проверяет и сохраняет лучший чекпоинт. Максимум B остаётся 35 эпох с `patience=12`; фактически выполненное число записывается в `train_summary.json`. Этап A и его независимая оценка повторно не запускаются: продолжение поддерживает `--resume-after-a`. Незавершённая первая попытка B сохранена отдельно в каталоге с суффиксом `interrupted_before_deadline`.

Сборщик принимает DFV16 под CC BY 4.0 и стартовый набор Kaggle под CC0, из которого берёт яблоки и бананы. Флаг `--open-images` принимает официальный CSV рамок обучающего сплита или готовый JSON-индекс. Из Open Images отбираются кадры с яблоками и грушами без групповых рамок, нарисованных фруктов и общей метки цитрусовых. Сохраните условия атрибуции каждого выбранного изображения Open Images. Сборщик пишет provenance и статистику, оставляя `val` пустой. Перед запуском валидатора добавьте подтверждённые собственные `train` и `val`, включая происхождение и принадлежность к серии. Для кадров только с мандаринами или лимонами нужен пустой файл меток. В смешанной сцене рамки ставятся на все целевые фрукты. [DFV16](https://zenodo.org/records/22783222) · [Стартовый набор Kaggle](https://www.kaggle.com/mbkinaci/fruit-images-for-object-detection/kernels) · [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html#bounding-boxes)

Флаг `--fruits360-ref` добавляет несколько кадров вращения целых мандаринов, клементинов и лимонов из указанного коммита Fruits-360. У этих кадров пустая разметка. Они учитываются как публичные данные. [Fruits-360, CC BY-SA 4.0](https://github.com/fruits-360/fruits-360-100x100#license)

Обучение сохраняет фактический режим AMP. При сбое `torch.unique` на Arc A770 можно попробовать `--xpu-labels-on-cpu`, который оставляет вычисления сети на XPU и переносит упаковку меток на CPU. Флаг поддерживают диагностика и `train_xpu_series.py`. Журналы находятся в `runs/xpu-series/logs/`. Stage B запускается, если средний F1 по трём исходным классам на том же пороге падает максимум на 0,05. `--short-medium` сокращает этап B для `m` до 35 эпох с `patience=12`. Параметр Ultralytics `erasing` записывается в настройках, но штатный конвейер детекции его не применяет.

Сводка после обучения находится в `comparison.md`. Каталог `winner/` содержит веса, отчёты и `app/inference_defaults.json` с выбранным порогом. Для развёртывания скопируйте эти файлы в проект и выполните штатную фиксацию параметров перед прогоном организаторов.

На Arc A770 под Windows одна диагностическая эпоха прошла в FP32 на `torch 2.11.0+xpu`, `torchvision 0.26.0+xpu`, `ultralytics 8.4.203` и Intel SYCL 2025.3.2. На этой машине AMP из PyTorch 2.11 требовал FP64 при масштабировании градиентов. Исходный PyTorch 2.15.0+xpu падал в Level Zero. Для повторения поставьте совместимые пакеты отдельно от основного `venv` и активируйте их только для запуска обучения.

```powershell
$overlay = Join-Path (Get-Location) 'pytorch-xpu-2.11'
python -m pip install --target $overlay --index-url https://download.pytorch.org/whl/xpu --extra-index-url https://pypi.org/simple 'torch==2.11.0+xpu' 'torchvision==0.26.0+xpu' 'intel-sycl-rt==2025.3.2'
$env:FRUIT_XPU_RUNTIME = $overlay
$env:PYTHONPATH = "$overlay;$((Resolve-Path scripts/xpu_windows_runtime).Path)"
python ml/xpu_smoke.py --weights weights/warmstart_m_4cls.pt --output runs/xpu-smoke-fp32 --no-amp
python ml/train_xpu_series.py --data datasets/fruit/data.yaml --warmstarts weights --output runs/fruit-medium --precision fp32 --sizes m --short-medium
```

Отдельный русский [отчёт о качестве](METRICS_REPORT.md) содержит состав данных, методику и итоговые показатели. Результаты своей выборки и организаторов в нём разделены. Сравнительные эксперименты с другими размерами модели не выполняются.

После выбора реального checkpoint скопировать его в `weights/best.pt` и опубликовать доступную ссылку. Нельзя считать COCO fallback финальной четырёхклассовой моделью.

## 6. Проверка качества

```bash
python ml/evaluate.py --weights weights/best.pt --images-dir datasets/fruit/images/val --labels-dir datasets/fruit/labels/val --conf 0.55 --iou 0.50 --sweep --output-dir runs/own_val
# После выбора порога повторить без --sweep с выбранным conf в новом --output-dir и зафиксировать его.
python ml/freeze.py --weights weights/best.pt --conf 0.55 --output configs/frozen.json
git add configs/frozen.json README.md
git commit -m "Freeze model and inference before organizer data"
# Затем создать сдаваемый тег и записать его в README до организаторского прогона.
```

`0.35` здесь — начальное значение, **не результат подбора**. Если собственная val выбрала другое значение, использовать его в freeze, веб-приложении (`FRUIT_CONF`) и отчёте. Sweep только на собственных данных: .15… .70 с шагом .05, максимум Macro F1, затем минимум MAE image/class, затем меньший conf при полном равенстве. `evaluate.py` читает provenance и оценивает только `source=own, eligible=1, split=val`; публичная val не смешивается с собственной.

AP рассчитывается независимо: инференс с `conf=0.001`, confidence сортируется стабильно; COCO 101-точечная огибающая precision, IoU .50:.05:.95, `area=all`, `maxDets=100` на изображение/категорию, без crowd/ignore (их нет в YOLO). Классы без GT исключаются из среднего AP, а поклассовой AP помечается N/A. Precision/Recall/F1 и подсчёт используют выбранный conf и жадное сопоставление 1-к-1 при IoU 0.50; Macro F1 всегда среднее **четырёх** F1, отсутствующий класс имеет F1=0. NMS IoU — отдельная настройка, не порог сопоставления.

Формулы: `MAE image/class = ΣᵢΣ꜀|predᵢ꜀−GTᵢ꜀|/(N×4)`, `MAE total/image = Σᵢ|Σ꜀predᵢ꜀−Σ꜀GTᵢ꜀|/N`. Вторая величина может скрывать ошибки между классами и поэтому публикуется отдельно. `runs/own_val/metrics.json` и `metrics.md` содержат оба MAE, AP, четыре P/R/F1, конфигурацию, SHA256 весов и железо; `predictions_ap.json` сохраняет низкопороговые предсказания, `errors/` — до 10 FP/FN кадров (GT зелёный, Pred красный).

**Собственная проверочная выборка** — пока не предоставлена, числа не измерены:

| Класс | Precision | Recall | F1 |
|---|---:|---:|---:|
| apple | TBD | TBD | TBD |
| banana | TBD | TBD | TBD |
| pear | TBD | TBD | TBD |
| orange | TBD | TBD | TBD |
| Macro F1 / mAP50 / mAP50:95 | TBD | TBD | TBD |
| MAE image/class / MAE total/image | TBD | TBD | — |

**Набор данных организаторов** — ожидаются 100 новых фото, 20 фактически пустых и ≥50 GT каждого класса; это условия набора, не результат нашего прогона:

| Класс | Precision | Recall | F1 |
|---|---:|---:|---:|
| apple | TBD | TBD | TBD |
| banana | TBD | TBD | TBD |
| pear | TBD | TBD | TBD |
| orange | TBD | TBD | TBD |
| Macro F1 / mAP50 / mAP50:95 | TBD | TBD | TBD |
| MAE image/class / MAE total/image | TBD | TBD | — |

После открытия набора, без изменения модели/порога/preprocessing:

```bash
python ml/predict_organizer.py --weights weights/best.pt --images-dir datasets/organizer --freeze configs/frozen.json --format json --output-dir runs/organizer_json --visualize 5
# Если объявлен CSV или YOLO, доступны аналогичные команды:
python ml/predict_organizer.py --weights weights/best.pt --images-dir datasets/organizer --format csv --output-dir runs/organizer_csv
python ml/predict_organizer.py --weights weights/best.pt --images-dir datasets/organizer --format yolo --output-dir runs/organizer_yolo
```

До открытия данных зафиксировать веса, рабочий conf и preprocessing: EXIF transpose → RGB → Ultralytics letterbox, imgsz, NMS IoU, device, max_det=300, rect=True, augment=False, half=False. Freeze содержит SHA256 весов, исходного кода и версии библиотек; runner требует совпадения и **закоммиченный** manifest. Подмена conf отклоняется. Экспорт: JSON/CSV по умолчанию PDF ID 1–4 (поле `yolo_class_id` сохраняет 0–3); при объявленном нулевом формате добавить `--id-base 0`. YOLO всегда 0–3 и ровно 5 колонок; confidence лежит отдельно в JSON. Координаты JSON/CSV — xyxy пиксели после EXIF; YOLO — нормированные xywh. Пустые изображения сохраняются явно. Формат нужно согласовать с организаторами заранее.

`run_summary.json`: количество фото, **предсказанные** пустые кадры, распределение классов, время, железо, хеши входов и freeze. Дополнительный `predictions_ap.json` во всех форматах сохраняет отдельный прогон при conf=0.001 для организаторского AP; его нельзя заменять предсказаниями рабочей точки. ID и система координат описаны в самом JSON. Время рабочего и AP прогонов сохраняется отдельно. Без организаторской GT качество и число фактически пустых кадров неизвестны: runner не выдумывает метрики. На организаторских данных запрещены дообучение, sweep, ручные исправления предсказаний. После прогона, по дополнительному ТЗ, допускается ровно один коммит только `README.md` с фактическими результатами/ссылками; файлы прогона передать отдельно, не добавляя их коммитом.

**Скорость и ПК:** время обученной модели TBD; OS/CPU/RAM/GPU/Python и версии библиотек автоматически пишутся в отчёты. Замер после одного прогрева, с синхронизацией CUDA/MPS; включает preprocessing/inference/NMS, исключает дисковое чтение, загрузку модели и прогрев. Для AP скорость измеряется при conf=0.001 и явно подписана; организаторский run измеряет рабочий conf. Эти времена нельзя напрямую сравнивать без одинаковой конфигурации и железа.

## 7. Тесты и проверки

```bash
python -m pip install -r requirements-dev.txt
pytest -v
# Дополнительно, если установлен Node.js: асинхронные сценарии интерфейса
node --test tests/test_ui_state.cjs
python ml/validate_dataset.py --help
python ml/evaluate.py --help
python ml/predict_organizer.py --help
python ml/train.py --help
python ml/auto_label.py --help
python ml/freeze.py --help
python scripts/download_weights.py --help
```

Пять исходных API-тестов сохранены. Добавлены синтетические тесты AP/F1/двух MAE, дубликатов боксов, FP на пустом кадре, FN, фиксированных четырёх классов и независимости AP от рабочего conf; проверки USDA/массы/экспорта, антиколлизий подписей, происхождения данных, минимальных квот/утечек, freeze, ID экспорта и офлайн UI. Синтетические тесты не являются результатами качества обученной модели.

Фактическая проверка сдаваемых тестов 5 декабря 2026: **47 passed in 5.56s**, Windows/Python 3.12.0; дополнительно **3 passed** в Node.js для смены фото и завершения устаревших запросов. Все семь CLI `--help` ранее прошли. Реальный `python run.py` стартовал; `/`, `/health`, `/api/health`, `/api/config`, `/static/styles.css` вернули 200. В браузере проверены загрузка и смена фото во время обработки, детали с уверенностью в процентах, оригинал, пересчёт порции, сохранение, история после перезапуска сервера и JSON-экспорт. Ошибок JavaScript не обнаружено. При отсутствии весов показана ошибка, повтор доступен, сохранение заблокировано. Эти функциональные проверки не являются итоговой оценкой YOLO11m. Docker здесь не установлен. CI для 3.11–3.13 подготовлен, облачный запуск пока не подтверждён. Подробности — `IMPLEMENTATION_REPORT.md`.

Дополнительно: независимый AP сравнен с `pycocotools==2.0.11` на 40 фиксированных синтетических сценах с ties/FP/FN/дубликатами, максимальная абсолютная разница `1.11e-16`. Для повторения (не требуется приложению): `pip install pycocotools==2.0.11`, затем `python scripts/check_coco_parity.py`. Оценка/sweep/freeze и организаторский CLI в JSON/CSV/YOLO прошли сквозную проверку с **необученными случайными весами и синтетическим кадром** во временном репозитории; незакоммиченный manifest и изменённый conf отклонены. Эти проверки подтверждают работоспособность команд, не качество модели.

## 8. Демонстрация и ограничения

Сценарий: загрузить JPEG/PNG → посмотреть рамки и counts → ввести фактическую массу → сохранить → открыть историю → выгрузить выбранные записи → перезапустить и показать сохранённую запись. Для сравнения оригинала предусмотрен переключатель. Подписи сдвигаются в свободное место в пределах изображения; если для плашки физически нет места, она пропускается, рамка и таблица детекций сохраняются.

Материалы для добавления после реальной проверки: снимок UI с собственными фруктами, история и CSV/JSON; FP/FN из `runs/own_val/errors/`; ссылка на 5-минутную презентацию и примеры прогона. Эти материалы пока не предоставлены. Не подставлять сгенерированные изображения или синтетические боксы в отчёт о собственной съёмке.

Ограничения: COCO не содержит груш; финальные веса должны быть дообучены на всех четырёх классах. Экраны/упаковки нужно включить в hard negatives и проверить на собственной val; сам код не гарантирует их отсеивание без обучения. Гиперреалистичные 3D-муляжи с аналогичной формой/текстурой могут быть неотличимы на одиночном RGB-кадре. Перекрытия, маленькие/размытые объекты и необычное освещение создают FP/FN. Масса и КБЖУ справочные, пользователь вводит массу вручную. Изменение порога UI после freeze не должно использоваться для организаторского прогона: runner читает зафиксированное значение.

## 9. Участники и источники

Участники: **Зарипов Арслан** и **Огородников Роман**. Команда выполнила собственную съёмку и разметку, подготовку данных, обучение и проверку модели, разработку приложения и тестирование. Индивидуальное распределение работы в этой сводке не уточнено.

Внешние компоненты и источники: [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/) и её лицензия AGPL-3.0/условия Ultralytics; [Kaggle fruit-images-for-object-detection](https://www.kaggle.com/datasets/mbkinaci/fruit-images-for-object-detection); [Open Images v7](https://storage.googleapis.com/openimages/web/index.html); [COCO evaluator](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py); FastAPI, SQLAlchemy, Pillow, PyTorch, NumPy. Использование инструментов помощи в программировании отражено в истории изменений; участникам нужно понимать код и уметь объяснить его на защите.

USDA FoodData Central, SR Legacy, сырые продукты, на 100 г съедобной части:

| Класс / FDC | Ккал | Белки, г | Жиры, г | Углеводы, г | Клетчатка, г | Средний плод, г |
|---|---:|---:|---:|---:|---:|---:|
| [apple 171688](https://fdc.nal.usda.gov/food-details/171688/nutrients) | 52 | 0.26 | 0.17 | 13.81 | 2.4 | 182 |
| [banana 173944](https://fdc.nal.usda.gov/food-details/173944/nutrients) | 89 | 1.09 | 0.33 | 22.8 | 2.6 | 118 |
| [pear 169118](https://fdc.nal.usda.gov/food-details/169118/nutrients) | 57 | 0.36 | 0.14 | 15.2 | 3.1 | 178 |
| [orange 169097](https://fdc.nal.usda.gov/food-details/169097/nutrients) | 47 | 0.94 | 0.12 | 11.8 | 2.4 | 131 |

Округления углеводов 22.8/15.2/11.8 взяты из дополнительного ТЗ. Исходные более точные SR Legacy 22.84/15.23/11.75 сохранены отдельно в `sr_legacy_per_100g`; не называем округления полной исходной точностью USDA. Прямую онлайн-сверку всех четырёх записей в текущем сеансе завершить не удалось; FDC ID, исходные записи и это ограничение сохранены явно. Калькулятор использует таблицу ТЗ, формулу `на_100г × масса/100` и десятичное округление HALF_UP до 0.01; source/basis/FDC ID входят в UI и экспорт.
