# Отчёт о доработке FruitLens

Дата: 4 декабря 2026. Репозиторий: Xxxkat10xxX/testrepo. Рабочая ветка: `codex/fruitlens-hackathon`. Исходная ветка `claude/beautiful-brahmagupta-wowzkg` и её коммит `c9589f192d4a01ce09a07c5e4ed375f3b191557d` не изменялись; ветки main в исходном репозитории нет.

## Изменения A–E

- **A:** `app/static/index.html` переведён на локальный `app/static/styles.css`, сохранены drag/drop, карточки, история, экспорт и адаптивная сетка. Общие DEFAULT_CONF=0.35 / matching IoU=0.50 в `app/config.py`; NMS IoU хранится отдельно. `app/detector.py` не скачивает веса при инференсе, отключает сетевые проверки/телеметрию YOLO, разрешает коллизии подписей. `/health` добавлен рядом с сохранённым `/api/health` в `app/main.py`. USDA: `app/resources/usda_fdc_nutrition.json`, `app/nutrition.py`, `app/export.py` — клетчатка, база на 100 г, источник/FDC, явное округление HALF_UP. Поля/маршруты прежнего API сохранены, изменения экспорта добавочные.
- **B:** созданы `ml/__init__.py`, `common.py`, `metrics.py`, `validate_dataset.py`, `auto_label.py`, `train.py`, `configs/data.yaml`, `evaluate.py`, `freeze.py`, `predict_organizer.py`. Реализованы квоты собственных данных, отдельная публичная статистика, обязательный provenance, MD5/dHash, series/original leakage; строгая разметка; COCO-предразметка; воспроизводимое обучение; независимые метрики; AP на низком пороге и рабочая точка; анализ FP/FN; зафиксированный организаторский прогон и три формата экспорта.
- **C:** `scripts/download_weights.py`, `Dockerfile`, `docker-compose.yml`, `.dockerignore`; фиксированные `requirements.txt`, `requirements-dev.txt`, `requirements-ml.txt`; `.github/workflows/tests.yml` с Python 3.11–3.13; `.gitattributes` и `.gitignore`. URL/Google Drive скачиваются явно, временный файл заменяется только после проверки; поддержан SHA256. Docker использует Python 3.11 и CPU PyTorch, тома data/weights.
- **D:** сохранён исходный `tests/test_api.py`. Добавлены `test_metrics.py`, `test_nutrition_and_export.py`, `test_labels_layout.py`, `test_dataset_pass.py`, `test_freeze_and_organizer.py`, `test_offline.py`, `test_download_weights.py`; `pytest.ini`. `scripts/check_coco_parity.py` — отдельная воспроизводимая сверка с COCO, без обязательной зависимости pycocotools для приложения.
- **E:** `README.md` содержит ровно девять разделов, команды всех ML-этапов, формулы, источники, таблицы собственной/организаторской проверки и реальные ограничения. Добавлен этот отчёт и подготовлен `PR_DESCRIPTION.md`.

## pytest -v

Команда: `.venv/Scripts/python.exe -m pytest -v`.

Результат: **40 passed in 2.71s**, Windows/Python 3.12.0, pytest 8.3.4. Исходные пять API-тестов зелёные; предупреждений pytest нет. В этой среде Windows тестовому клиенту потребовался доступ к локальным соединениям; первый ограниченный запуск зависал внутри `socket.socketpair`, до обработки API. Полный разрешённый запуск завершился успешно, код тестов не обходил это ограничение.

Проверены идеальная детекция, FP на пустом кадре, FN, двойной бокс на один GT, IoU sweep, AP maxDets и precision envelope, отсутствующий GT, Macro F1 по четырём классам, два разных MAE; точные порции USDA, CSV/JSON; коллизии/границы подписей, валидные и ошибочные метки, достижимость всех собственных минимумов и утечки серий; freeze, ID и пустые кадры экспорта; атомарная загрузка весов и отказ от HTML вместо модели; локальные ресурсы UI и отсутствие неявной загрузки модели.

## CLI --help

Успешны все команды:

```text
python ml/validate_dataset.py --help
python ml/evaluate.py --help
python ml/predict_organizer.py --help
python ml/train.py --help
python ml/auto_label.py --help
python ml/freeze.py --help
python scripts/download_weights.py --help
```

## Отсутствие CDN

`rg -n 'https?://' app/static` не нашёл совпадений. Нет внешних JS/CSS/шрифтов в пользовательском HTML. USDA-ссылки формируются из локального справочника и открываются только при выборе пользователем. CSS отдаётся локально по `/static/styles.css`. Автоматические developer docs FastAPI по `/docs` по-прежнему используют стандартные ресурсы Swagger; пользовательское приложение от них не зависит, офлайн OpenAPI JSON доступен по `/openapi.json`.

## Запуск и health

Реальный `python run.py` запущен на временном локальном порту с изолированной SQLite. Старт без traceback, ответы: `/` 200, `/health` 200, `/api/health` 200, `/api/config` 200, `/static/styles.css` 200. Сервер явно сообщил, что обученные веса отсутствуют. В браузере проверены оформление и переключение на пустую историю; ошибок JavaScript нет. Временный сервер после проверки остановлен.

Это проверка приложения без best.pt; readiness модели отдельно отражена в `model.loaded`. Реальный локальный инференс и CLI дополнительно проверены на случайно инициализированной четырёхклассовой YOLO11 и синтетическом кадре: это технический smoke, не обучение и не оценка качества.

## Независимые метрики и организаторский прогон

NumPy AP сравнен с официальным COCOeval из `pycocotools==2.0.11` на 40 seeded синтетических сценах. Максимальная абсолютная разница AP — **1.11e-16**. Алгоритм: bbox/area-all, без crowd/ignore, 101 recall point, IoU .50:.05:.95, maxDets=100 на image/class, стабильный confidence sort и 1:1 matching.

AP на conf=0.001 вычисляется отдельно от рабочей точки. В организаторском runner автоматически сохраняются оба потока: рабочий экспорт и `predictions_ap.json`. Без организаторской GT метрики качества не выдаются. Macro F1 включает все четыре класса; AP исключает классы без GT и сообщает это явно.

В отдельном временном Git-репозитории со случайными весами и синтетическим кадром успешно исполнены JSON, CSV и YOLO CLI. Проверены: рабочий экспорт, низкопороговый AP JSON, run_summary, отказ при незакоммиченном freeze и при изменении рабочего conf. Unit-тесты проверяют замену SHA весов/preprocessing/кода. Финальные веса, порог, исходный код, версии библиотек и preprocessing должны быть зафиксированы до доступа к организаторским данным; текущий рабочий проект ещё не заморожен для сдачи.

JSON/CSV: по умолчанию ID 1–4 из PDF плюс `yolo_class_id` 0–3; опционально `--id-base 0`. YOLO: строго 0–3 и пять полей, confidence отдельно. Пустые кадры не теряются. Низкопороговые предсказания не заменяются отсечённой рабочей точкой.

## Зависимости и ограничения проверки

`pip check`: **No broken requirements found** после установки полного ML-набора. Разрешение зафиксированных ML-зависимостей на Windows/Python 3.12 прошло. Для Python 3.11 и 3.13 по официальным PyPI-метаданным проверены совместимые Windows wheels всех 24 прямых pins с pydantic-core. Фактические тесты на 3.11/3.13 и на Linux/macOS здесь не исполнялись; CI-матрица подготовлена. Docker/Compose не установлен, сборка не заявляется проверенной.

Онлайн-сверка четырёх USDA FDC через официальный сайт/API не завершилась из-за сетевых ошибок (сброс соединений). Значения из приложенного ТЗ реализованы, исходные SR Legacy сохранены отдельно: углеводы banana 22.84 → 22.8, pear 15.23 → 15.2, orange 11.75 → 11.8. Тесты подтверждают реализованные значения и расчёт, а не успешную новую онлайн-верификацию.

## Команды после загрузки 220 фотографий

Здесь ожидается, что команда уже разместила изображения в `datasets/fruit/images/{train,val}`, создала ручную разметку в `labels/{train,val}` и заполнила `provenance.csv`. До разметки можно использовать первую команду; груши и все спорные боксы проверяются вручную.

```bash
python ml/auto_label.py --images-dir datasets/raw --model yolo11x.pt --conf 0.25 --output-dir runs/prelabels
python ml/validate_dataset.py --data datasets/fruit --output runs/dataset_validation.json
python ml/train.py --data ml/configs/data.yaml --model yolo11n.pt --epochs 100 --imgsz 640 --batch 8 --name fruitlens --seed 42 --device cpu
# Скопировать выбранный runs/train/fruitlens/weights/best.pt в weights/best.pt.
python ml/evaluate.py --weights weights/best.pt --images-dir datasets/fruit/images/val --labels-dir datasets/fruit/labels/val --conf 0.35 --iou 0.50 --sweep --output-dir runs/own_val
# Использовать фактически выбранный на собственной val порог вместо примера 0.35.
python ml/evaluate.py --weights weights/best.pt --images-dir datasets/fruit/images/val --labels-dir datasets/fruit/labels/val --conf 0.35 --iou 0.50 --output-dir runs/own_val_final
python ml/freeze.py --weights weights/best.pt --conf 0.35 --output configs/frozen.json
git add configs/frozen.json README.md
git commit -m "Freeze model and inference before organizer data"
# Создать/опубликовать сдаваемый тег, внести SHA/ссылки в README до прогона.
python ml/predict_organizer.py --weights weights/best.pt --images-dir datasets/organizer --format json --output-dir runs/organizer_json --visualize 5
python ml/predict_organizer.py --weights weights/best.pt --images-dir datasets/organizer --format csv --output-dir runs/organizer_csv
python ml/predict_organizer.py --weights weights/best.pt --images-dir datasets/organizer --format yolo --output-dir runs/organizer_yolo
```

Необходимы: собственные фото и аудит серий, хотя бы один реальный запуск дообучения, публикация весов/SHA256/журналов, собственные метрики и ошибки, окончательный freeze до открытия организаторского набора, реальный прогон и передача автоматических результатов. Затем заполнить README реальными организаторскими результатами/ссылками одним разрешённым коммитом только README. Не добавлять отчёты/код/веса в этот послепрогонный коммит. Данных, результатов обучения и качества модели в текущем запросе нет; они не выдуманы.

## GitHub и PR

GitHub plugin использован для чтения репозитория и попытки создания отдельной ветки. Запись отклонена GitHub с **403 Resource not accessible by integration**; подключение имеет только чтение (`push=false`). Обычный `git push -u origin codex/fruitlens-hackathon` также вернул 403: у текущего Git-подключения нет прав записи в этот репозиторий. Это ограничение прав GitHub, а не результат тестирования. **Удалённая ветка и PR не созданы; исходная ветка не изменена.** Описание PR готово в `PR_DESCRIPTION.md`, все изменения сохранены локальным коммитом в отдельной ветке. Рядом с каталогом репозитория подготовлены переносимые `fruitlens-hackathon.bundle` и `fruitlens-hackathon.patch`.

После получения прав владелец может выполнить в этом локальном репозитории `git push -u origin codex/fruitlens-hackathon` и открыть PR в `claude/beautiful-brahmagupta-wowzkg`, используя подготовленное описание. Bundle можно импортировать в другой клон: `git fetch /path/to/fruitlens-hackathon.bundle codex/fruitlens-hackathon:codex/fruitlens-hackathon`. Для проверки переносимого файла: `git bundle verify /path/to/fruitlens-hackathon.bundle`.
