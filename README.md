# ShelfVision

Детектор фейсингов собственной продукции на полках. По фото полки модель находит
и считает фейсинги (`Our_brand`), чтобы контролировать работу мерчандайзеров.

Текущая версия — **детектор фейсингов + классификатор брендов**. Детектор
работает с 1 классом `Our_brand`; классификатор различает 11 брендов по кропам.

## Расположение

* **Код проекта:** `C:\Users\Lenovo\OneDrive\Документы\ShelfVision`
* **Данные:** `D:\ShelfVision` (датасеты и производный split)

Пути к данным заданы в `src/config.py` (`DataConfig`) и указывают на D.

## Структура

```
C:\Users\Lenovo\OneDrive\Документы\ShelfVision\   # код
├── src/
│   ├── config.py              # конфиги, пресеты детекторов и режимов дообучения
│   ├── weights.py             # скачивание SKU-110K весов с Hugging Face
│   ├── mlflow_utils.py        # SQLite tracking, run-хелперы
│   ├── dataset/
│   │   ├── versioning.py      # версия датасета и логирование в MLflow
│   │   ├── yolo.py            # чтение/запись YOLO-лейблов, data.yaml
│   │   ├── classification.py  # аудит классификатора, классы, дубликаты
│   │   └── validate.py        # валидация, дубликаты по SHA-256, утечки
│   ├── eval/                  # mAP, подсчёт фейсингов
│   ├── train/
│   │   ├── yolo.py            # YOLO / RT-DETR через Ultralytics
│   │   ├── hf_detr.py         # DETR / Deformable DETR через transformers
│   │   ├── experiments.py     # матрица экспериментов детекторов
│   │   ├── classifier.py      # классификатор + дисбаланс + selective aug
│   │   ├── classifier_experiments.py  # матрица и лидерборд классификатора
│   │   └── strategies.py      # freeze / LoRA для HF DETR
│   ├── compare.py             # сводные таблицы, графики, худшие изображения
│   ├── infer.py               # инференс и визуализация GT + предсказаний
│   ├── pipeline.py            # детектор → кропы 512 → классификатор
│   └── eda.py
├── app/                       # FastAPI: auth, загрузки, статистика, отчёты
│   ├── main.py
│   ├── models.py
│   ├── routers/
│   ├── services/
│   └── templates/
├── notebooks/
│   ├── 01_data.ipynb              # сборка split и версия датасета
│   ├── 02_detectors.ipynb         # полная матрица YOLO / RT-DETR / HF DETR
│   ├── 03_report_inference.ipynb  # лидерборд, чемпион, графики, инференс
│   ├── 04_classifier.ipynb        # классификатор, дисбаланс, selective aug
│   └── 05_final_train.ipynb       # финальные V5/V2 модели и связка
├── weights/                   # базовые и финальные веса
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md

D:\ShelfVision\                                  # данные
├── DataserV4\                 # предыдущий датасет детектора
├── DatasetV5\                 # финальный датасет детектора, 1 класс Our_brand
├── DatasetClassificationV1\   # предыдущий датасет классификатора
├── DatasetClassificationV2\   # финальный датасет классификатора, 512×512
└── Исходники классификации\   # исходные кропы
```

## Данные

`DataserV4`: 234 изображения, 1 класс `Our_brand`, 3630 боксов.
Используется **как есть**, без пересплита и без определения сцен/магазинов.

| split | images | boxes | empty |
|-------|--------|-------|-------|
| train | 164    | 2445  | 73    |
| valid | 47     | 817   | 18    |
| test  | 23     | 368   | 8     |

`01_data.ipynb` проверяет структуру, нормализует `data.yaml` под прямые пути
и ищет одинаковые файлы по SHA-256 (включая утечки между сплитами).

### Классификатор

`D:\ShelfVision\DatasetClassificationV1` — 3622 размеченных кропа 512×512,
11 классов. `Unlabeled` (8 файлов: 4/1/3 по split) исключён. Разбиение:
train 2538, valid 543, test 541; точных дубликатов и утечек нет.

Сильный дисбаланс: от 785 (`Dr Korner круглые`) до 16 (`Sante круглые`)
примеров в train. В обучении используются:

* `WeightedRandomSampler` с `power=0.5`;
* взвешенный CrossEntropy (`sqrt_inverse`, средний вес = 1);
* **выборочная аугментация**: усиленные повороты/кроп/цвет/erasing только
  для классов ниже медианы, обычная — для остальных;
* val/test не аугментируются.

Сравниваются 4 архитектуры в режиме `full` с imbalance-стратегией `sampler`
и выборочной аугментацией:

* ConvNeXt-Tiny (`torchvision`, batch 8);
* Swin Transformer Tiny (`torchvision`, batch 4);
* EfficientNetV2-S (`torchvision`, batch 8);
* ResNet-50d (`timm`, batch 8).

Режимы дообучения — как у детектора:

| режим | что обучается | lr головы | lr backbone |
|---|---|---:|---:|
| `full` | всё | `1.0 × lr` | `0.1 × lr` |
| `partial` | последний блок + голова | `0.5 × lr` | `0.05 × lr` |
| `backbone` | только голова | `0.3 × lr` | заморожен |
| `aggressive` | только голова, консервативно | `0.2 × lr` | заморожен |

В текущей матрице используется `full`; остальные режимы доступны для отдельных
экспериментов. Плюс warmup 2 эпохи и cosine-затухание. Абляция дисбаланса
идёт на быстром `resnet18`. Каждый run логирует версию
датасета, class counts/weights, историю эпох, per-class отчёт, confusion matrix,
превью и `best.pt` в MLflow. В конце ноутбука строится F1 по классам для всех
4 моделей. В ноутбуке есть leaderboard-графики и quality gate:
если `test_macro_f1 < 0.75` или `balanced_accuracy < 0.70`, чекпоинт не
экспортируется, а слабые классы (F1 < 0.60) выводятся списком для доразметки.
Лидерборд выбирает лучшую только из 4 матричных моделей; ablation показывается
отдельно и не участвует в выборе чемпиона.

## Установка

```powershell
conda create -n shelfvision python=3.11 -y
conda activate shelfvision

# CUDA-сборка torch под вашу видеокарту (GTX 1650, 4 ГБ)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

## Веса

Все базовые веса лежат в `weights/`:

```
weights/
├── yolo11n.pt
├── yolo11s.pt
├── rtdetr-l.pt
├── sku110k-yolo11-n640.pt
└── sku110k-yolo11-s640.pt
```

После `04_classifier.ipynb` лучший классификатор экспортируется в
`weights/classifier_best.pt`. Обученные чекпоинты остаются в
`runs/<family>/<run>/weights/best.pt` и дублируются в MLflow.
`src/weights.py` сам скачивает недостающие базовые веса именно в `weights/`,
независимо от текущей папки запуска.

## Быстрый старт

1. `notebooks/01_data.ipynb` — проверить `D:\ShelfVision\DataserV4`,
   нормализовать `data.yaml`, найти дубликаты и записать версию в MLflow.
2. `notebooks/02_detectors.ipynb` — полная матрица: YOLO11n/s SKU-110K
   (full/partial/backbone/aggressive), COCO-бейзлайны, RT-DETR-L и HF DETR
   (full/decoder_only/backbone/lora). `SKIP_FINISHED=True` пропускает готовые run'ы.
3. `notebooks/03_report_inference.ipynb` — единая таблица, графики, выбор
   чемпиона по количеству верных боксов и визуальный инференс.
4. `notebooks/04_classifier.ipynb` — аудит дисбаланса, сохранённая абляция
   sampler/loss/selective aug, матрица ConvNeXt-Tiny / Swin-T / EfficientNetV2-S /
   ResNet-50d в режиме `full` с `sampler`, test-метрики, F1 по классам,
   leaderboard-графики, quality gate, инференс и экспорт
   `weights/classifier_best.pt` только при достаточном качестве.
5. `notebooks/05_final_train.ipynb` — финальный детектор на `DatasetV5`,
   финальный классификатор на `DatasetClassificationV2`, quality gate,
   экспорт `detector_final.pt` / `classifier_final.pt` и проверка связки.

Всё запускается из ноутбуков. Прогресс и превью смотрите в MLflow UI.

## Веб-приложение

FastAPI + PostgreSQL + локальное хранение файлов.

```powershell
copy .env.example .env
docker compose up --build
```

- UI: `http://localhost:8000`
- Swagger: `http://localhost:8000/docs`
- Health: `http://localhost:8000/health`

Роли: `admin`, `manager`, `operator`.
Стартовый администратор задаётся через `ADMIN_EMAIL` / `ADMIN_PASSWORD`.

Функционал:

- загрузка одного фото, нескольких фото, ZIP и серверной папки;
- дерево папок и рекурсивные счётчики по брендам;
- статистика и графики;
- PDF/XLSX-отчёты;
- аудит действий и JSON-логирование.

Для локального запуска без Docker:

```powershell
uvicorn app.main:app --reload
```

Для локального запуска нужен PostgreSQL и `DATABASE_URL`.

Или из Python:

```python
from src.config import DataConfig, build_yolo_experiment
from src.train.yolo import train_detector

cfg = build_yolo_experiment(
    detector_preset="yolo11n_sku110k",
    finetune_preset="backbone",
    data=DataConfig(),
    epochs=100,
    batch=8,
    imgsz=640,
)
summary = train_detector(cfg, experiment_name="shelfvision-detector")
```

## MLflow

Tracking — SQLite (`mlflow.db`), артефакты — `mlruns/`.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Каждый тренировочный run логирует:

* конфиг и git-commit (если проект в git);
* версию датасета: `dataset.name`, `dataset.version`, `dataset.fingerprint`;
* `data.yaml` и `dataset_report.json`;
* метрики по эпохам, mAP50 / mAP50-95 на val и test;
* MAE / RMSE / exact-match подсчёта фейсингов;
* веса `best.pt`.

## Железо и советы

GTX 1650 4 ГБ и 16 ГБ RAM: для стабильного запуска используйте `workers=0`,
`cache=False`, `amp=False`. Рабочие значения — YOLO11n `batch=4`, YOLO11s
`batch=2`, RT-DETR-L `batch=1`, HF DETR `batch=1`, `grad_accum=8`,
`grad_checkpointing=True`. Если всё равно не хватает памяти: сначала уменьшите
`batch`, затем `imgsz` / `max_size`. Для классификатора на GTX 1650
используйте `amp=False`: AMP на этой связке даёт NaN на первом батче.
Перед запуском закройте Steam/Chrome/игры: при 14 ГБ RAM и 4 ГБ VRAM
они легко съедают 2–3 ГБ памяти, после чего будет CUDA/CPU OOM.
Батчи классификатора уже уменьшены: ConvNeXt/EfficientNetV2/ResNet-50d — 8,
Swin-T — 4. Если всё равно OOM — уменьшите до 4/2.
Для быстрого сравнения в ноутбуке стоит `image_size=320` и 15 эпох;
для финального качества поставьте `image_size=384` и больше эпох.
Для классификатора `workers=2` используются только для train.
Val/test всегда идут с `workers=0`: на Windows несколько persistent
DataLoader'ов могут зависнуть на shared memory. Если появляется
`RuntimeError ... shared file mapping ... error code 1455`, верните
train `workers=0` или увеличьте pagefile. `cudnn.benchmark=True` включён.

## Статус

- [x] Готовый `DataserV4`, нормализованный `data.yaml`, проверка дубликатов
- [x] Версионирование датасета в MLflow
- [x] YOLO / RT-DETR (Ultralytics), несколько freeze-режимов
- [x] DETR (HF), full/freeze/LoRA
- [x] Матрица экспериментов и ноутбуки
- [x] Сравнение моделей, графики и худшие изображения по ошибке подсчёта
- [x] Инференс с визуализацией GT + предсказаний
- [x] Полная матрица детекторов, LoRA всегда в HF DETR
- [x] Выбор чемпиона по количеству верных боксов (MAE / exact / recall@0.5)
- [x] Превью `GT | pred` во время обучения
- [x] Датасет классификатора, аудит дисбаланса, дубликатов и утечек
- [x] Классификатор: sampler + weighted loss + selective augmentation
- [x] Матрица классификаторов и лидерборд
- [ ] Разметка 1000 фото и финальное дообучение детектора
- [ ] FastAPI-демо связки детектор + классификатор
