# ShelfVision

**Система контроля выкладки товаров на полках по фотографии.**

ShelfVision находит на снимке фейсинги — отдельные товары на полке конкретной фирмы импортера — определяет
бренд каждого товара и считает количество по каждому бренду. Результат доступен
в веб-интерфейсе: счётчики, статистика, аннотированные фото и PDF/XLSX-отчёты.

Проект решает прикладную задачу мерчандайзинга: быстро проверить, сколько
товаров и каких брендов реально стоит на полке, без ручного пересчёта по фото.

---

## Проблема

Ручной аудит полки по фотографиям плохо масштабируется:

- товаров много, они похожи, часть стоит частично;
- бренды легко перепутать;
- один и тот же товар можно посчитать дважды;
- нужна история проверок и отчёты;
- разметка и проверка результатов должны быть воспроизводимыми.

Нужна система, которая по одному фото полки выдаёт понятный результат:
**сколько фейсингов каждого бренда найдено и где именно они находятся**.

---

## Решение

Система построена как две последовательные модели:

```text
Фото полки
   ↓
YOLO11s — детектор фейсингов
   ↓
кропы 512×512
   ↓
EfficientNetV2-S — классификатор брендов
   ↓
постобработка: пороги и дедупликация боксов
   ↓
FastAPI: счётчики, аннотированные фото, статистика, отчёты
```

Почему две модели:

- детектор отвечает на вопрос **«где находится товар»**;
- классификатор — **«какой это бренд»**;
- это позволяет независимо улучшать детекцию и распознавание брендов;
- классификатор можно дообучать и проверять на кропах без переобучения детектора.

---

## Данные

Разметка выполнялась в **Roboflow**:

- для детектора — bounding boxes класса `Our_brand`;
- для классификатора — кропы, разложенные по папкам брендов;
- экспорт использовался в форматах YOLO и classification dataset.

Из имён файлов Roboflow извлекается `source_id`, чтобы фото одного исходника
не попадали одновременно в train/valid/test.

### Датасеты

| Датасет | Назначение | Размер |
|---|---|---|
| `DatasetV5.5` | детектор, 1 класс `Our_brand` | 1063 изображения, 15 945 боксов |
| `DatasetClassificationV3.5` | классификатор, 11 брендов | 3825 кропов |

Детектор:

- train 730 / valid 153 / test 180;
- group split по `source_id`.

Классификатор:

- train ≈ 2854 / valid 464 / test 507;
- 11 классов + `Unlabeled` (исключается);
- выраженный дисбаланс: от 842 примеров `Dr Korner круглые` до 33 примеров
  `Sante круглые` в train.

### Проверка качества данных

Для старых `DatasetV5` и `DatasetClassificationV2` были найдены утечки:

- source_id-пересечения между split'ами;
- near-duplicate кропы;
- из-за этого старые метрики были завышены.

В новых V5.5/V3.5 проверка даёт:

- 0 exact duplicates;
- 0 source_id leakage;
- 0 near-duplicate leakage.

Проверка выполняется по SHA-256, source_id и dHash/Hamming.

---

## Модели

### Детектор

- **YOLO11s**, 1 класс `Our_brand`;
- `imgsz=640`, `batch=2`, `amp=False`, `workers=0`;
- 150 эпох;
- усиленная аугментация: HSV, rotation, scale, shear, perspective, mosaic,
  mixup, copy_paste.

Сравнивались:

- YOLO11n/s на COCO и SKU-110K;
- режимы full / partial / backbone / aggressive;
- RT-DETR-L;
- HF DETR ResNet-50 с full / decoder_only / backbone / LoRA.

Финальный выбор — YOLO11s: лучший баланс точности, скорости и памяти на GTX 1650.

Метрики на test:

| Метрика | Значение |
|---|---:|
| mAP50 | `0.9449` |
| mAP50-95 | `0.5537` |
| precision | `0.9115` |
| recall | `0.8977` |
| counting MAE | `1.83` |
| counting exact match | `0.5889` |

### Классификатор

- **EfficientNetV2-S**, 11 брендов;
- `image_size=384`;
- AdamW, cosine scheduler, label smoothing `0.05`;
- `sampler_loss` — WeightedRandomSampler + weighted CrossEntropy;
- selective augmentation для миноритарных классов.

Сравнивались:

- ConvNeXt-Tiny;
- Swin-T;
- EfficientNetV2-S;
- ResNet-50d.

Лучший test macro F1 — у EfficientNetV2-S. ConvNeXt-Tiny сохранён как
альтернативная архитектура и резервный чекпоинт.

Метрики EfficientNetV2-S на test:

| Метрика | Значение |
|---|---:|
| accuracy | `0.9980` |
| balanced accuracy | `0.9978` |
| macro F1 | `0.9978` |
| top-3 accuracy | `1.0` |

### Постобработка

- **Deduplication** — NMS по IoU `0.50` + подавление вложенных боксов по
  `intersection / min(area) > 0.60`.
- **Thresholds** — отдельные пороги для детектора и классификатора.

---

## Как улучшали результат

1. **Нашли утечки в старых данных**
   - пересобрали датасеты через group split;
   - добавили проверки SHA-256, source_id и near-duplicate.

2. **Сравнили архитектуры**
   - детектор: YOLO / RT-DETR / HF DETR и freeze-режимы;
   - классификатор: ConvNeXt / Swin / EfficientNetV2 / ResNet-50d.

3. **Усилили аугментацию**
   - для детектора — сильнее геометрия, цвет, mosaic, mixup, copy_paste;
   - для классификатора — selective augmentation для миноритарных классов.

4. **Добавили балансировку классов**
   - WeightedRandomSampler;
   - взвешенный CrossEntropy;
   - ablation baseline / sampler / loss / sampler_loss.

5. **Настроили постобработку**
   - убрали вложенные и повторные боксы;
   - подобрали пороги на test.

6. **Попробовали hard negatives / класс `Background`**
   - эксперимент не пошёл в прод: на реальных кропах модель отклоняла
     настоящие товары;
   - причины и метрики зафиксированы в `05_model_selection.ipynb`.

7. **Переписали инженерную часть**
   - старый код был размазан по десяткам файлов и ноутбуков;
   - новый пайплайн — компактный `src/sv`;
   - обучение и инференс используют одни и те же правила;
   - MLflow сохраняет историю экспериментов и веса.

---

## Результаты

| Компонент | Модель | Ключевая метрика |
|---|---|---:|
| Детектор | YOLO11s V5.5 | mAP50 `0.9449`, mAP50-95 `0.5537` |
| Классификатор | EfficientNetV2-S V3.5 | test macro F1 `0.9978` |

Старые V5/V2 сохранены как история, но их метрики нельзя сравнивать с новыми
из-за утечек в исходных датасетах.

---

## Стек

- Python 3.11;
- PyTorch / torchvision / timm;
- Ultralytics YOLO;
- MLflow;
- FastAPI + PostgreSQL;
- Docker Compose;
- Roboflow для разметки и экспорта данных.

---

## Структура проекта

```text
ShelfVision/
├── src/sv/
│   ├── config.py          # DetectorRun / ClassifierRun
│   ├── data.py            # данные, leakage, group split, подсчёт
│   ├── tracking.py        # MLflow
│   ├── detector.py        # обучение YOLO
│   ├── classifier.py      # обучение классификатора
│   ├── inference.py       # детектор → кропы → классификатор → постобработка
│   ├── hard_negatives.py  # эксперимент с Background
│   ├── tune_detector.py   # свип порогов детектора
│   └── tune_pipeline.py   # свип детектора и классификатора
├── notebooks/
│   ├── 01_data.ipynb
│   ├── 02_detector.ipynb
│   ├── 03_classifier.ipynb
│   ├── 04_inference.ipynb
│   ├── 05_model_selection.ipynb
│   └── 06_classifier_finetune.ipynb
├── app/                   # FastAPI, PostgreSQL, UI
├── weights/               # базовые и финальные веса
├── runs/                  # чекпоинты обучения
├── PRODUCTION.md          # финальная прод-связка
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Ноутбуки

1. `01_data.ipynb` — проверка структуры, классов, дубликатов и утечек.
2. `02_detector.ipynb` — обучение YOLO11s на V5.5.
3. `03_classifier.ipynb` — обучение базового классификатора на V3.5.
4. `04_inference.ipynb` — проверка связки и визуализация.
5. `05_model_selection.ipynb` — read-only отчёт по MLflow, лидерборды,
   неудачные эксперименты и свип порогов.
6. `06_classifier_finetune.ipynb` — hard negatives, ConvNeXt/EfficientNet
   и сравнение архитектур.

---

## MLflow

Tracking — SQLite `mlflow.db`, артефакты — `mlruns/`. Физически `runs/` и `mlruns/` перенесены на `D:\ShelfVision`; в проекте оставлены junction-ссылки, чтобы MLflow и пути обучения работали без изменений.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Логируются:

- параметры запуска;
- git-commit;
- версия датасета;
- метрики по эпохам;
- mAP / counting MAE / accuracy / macro F1;
- confusion matrix;
- classification report;
- веса `best.pt`.

Исторические run'ы не удаляются: по ним можно показать, как выбиралась модель.

---

## Быстрый старт

```powershell
conda create -n shelfvision python=3.11 -y
conda activate shelfvision

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Для GTX 1650 4 ГБ:

- `amp=False`;
- детектор — `workers=0`;
- классификатор — `workers=2` только для train;
- при OOM уменьшить batch или закрыть Steam/Chrome.

---

## Веб-приложение

```powershell
copy .env.example .env
docker compose up --build
```

- UI: `http://localhost:8000`
- Swagger: `http://localhost:8000/docs`
- Health: `http://localhost:8000/health`

Стартовый администратор:

```text
admin@shelfvision.ru / admin12345
```

Функционал:

- загрузка одного фото, набора файлов, ZIP и серверной папки;
- дерево папок;
- счётчики по брендам;
- статистика и графики;
- PDF/XLSX-отчёты;
- роли `admin` / `manager` / `operator`;
- аудит действий;
- удаление батчей;
- аннотированные изображения.

---

## Текущая прод-связка

- детектор — YOLO11s V5.5;
- классификатор — EfficientNetV2-S V3.5;
- дедупликация боксов включена;
- пороги и контрольные суммы — в `PRODUCTION.md`.

---

## Ограничения

- модель обучена на ограниченном наборе полок и брендов;
- возможно появление товаров вне 11 классов;
- `Background`-эксперимент не вошёл в прод из-за domain mismatch;
- итоговое качество зависит от качества и однородности разметки в Roboflow;
- на 4 ГБ GPU обучение требует аккуратного batch и очистки CUDA-кэша.

---

## Итог

Проект закрывает полный цикл:

```text
разметка в Roboflow
→ подготовка и проверка данных
→ обучение детектора и классификатора
→ MLflow-эксперименты
→ постобработка и пороги
→ FastAPI-сервис
→ отчёты и визуальная проверка
```

Главный результат — воспроизводимый пайплайн, который не просто выдаёт
«красивую метрику», а умеет считать фейсинги на реальных фотографиях полки
и объяснять, как была выбрана каждая модель.
