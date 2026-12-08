# ShelfVision

Детектор фейсингов собственной продукции на полках + классификатор брендов.

Детектор находит объекты класса `Our_brand`, классификатор определяет бренд
каждого кропа. Результат — количество фейсингов по брендам, аннотированные
изображения, статистика и отчёты в FastAPI-приложении.

Текущая финальная прод-версия: **`prod-v1.0.0`**. Модели, пороги и контрольные
суммы весов зафиксированы в [`PRODUCTION.md`](PRODUCTION.md).

## Структура

```text
ShelfVision/
├── src/sv/
│   ├── config.py        # DetectorRun / ClassifierRun и пресеты
│   ├── data.py          # данные, leakage, group-split, подсчёт
│   ├── tracking.py      # MLflow
│   ├── detector.py      # обучение YOLO + test-метрики
│   ├── classifier.py    # обучение классификатора + test-метрики
│   ├── inference.py     # детектор -> кропы 512 -> классификатор
│   ├── hard_negatives.py# эксперимент с классом Background
│   ├── tune_detector.py # свип порогов детектора
│   └── tune_pipeline.py # свип детектора + классификатора
├── notebooks/
│   ├── 01_data.ipynb
│   ├── 02_detector.ipynb
│   ├── 03_classifier.ipynb
│   ├── 04_inference.ipynb
│   ├── 05_model_selection.ipynb  # отчёт по выбору моделей и неудачным опытам
│   └── 06_classifier_finetune.ipynb  # hard negatives + ConvNeXt/EfficientNet
├── app/                 # FastAPI + PostgreSQL + UI
├── weights/             # базовые и финальные веса
├── runs/                # чекпоинты обучения
├── PRODUCTION.md         # финальный прод-конфиг и контрольные суммы
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Данные

Новые датасеты без утечек:

* `D:\ShelfVision\DatasetV5.5` — детектор, 1 класс `Our_brand`.
  Group-split по `source_id`: train 730 / valid 153 / test 180.
* `D:\ShelfVision\DatasetClassificationV3.5` — классификатор, 11 классов
  + `Unlabeled` (исключается), кропы 512×512.
  train 2854 / valid 464 / test 507.

Проверка: 0 exact duplicates, 0 source_id leakage, 0 near-duplicate leakage.

Старые `DatasetV5` и `DatasetClassificationV2` содержат утечки между split'ами.
Их метрики не сравнимы с новыми и не должны использоваться для финальных выводов.

## Прод-версия

`prod-v1.0.0` — финальная связка:

- детектор **YOLO11s V5.5**;
- классификатор **EfficientNetV2-S V3.5**, 11 классов, без `Background`.

Пороги и контрольные суммы весов описаны в [`PRODUCTION.md`](PRODUCTION.md).
Старые веса V5/V2 и эксперимент с `Background` сохранены отдельно.

## Установка

```powershell
conda create -n shelfvision python=3.11 -y
conda activate shelfvision

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Для GTX 1650 4 ГБ используйте `amp=False`, `workers=0` для детектора,
`workers=2` только для train классификатора.

## Обучение

Из ноутбуков:

1. `01_data.ipynb` — проверить структуру, классы и отсутствие leakage.
2. `02_detector.ipynb` — обучить `detector_final_v5_5` (YOLO11s, 150 эпох).
3. `03_classifier.ipynb` — обучить `classifier_final_v3_5`
   (ConvNeXt-Tiny, 30 эпох, `image_size=384`).
4. `04_inference.ipynb` — проверить связку и визуализацию.
5. `05_model_selection.ipynb` — read-only отчёт по MLflow: старые и новые
   run'ы, лидерборды детектора и классификатора, пометка leaky-датасетов.
   Результаты также сохраняются в `artifacts/model_selection/`.
6. `06_classifier_finetune.ipynb` — эксперименты с hard negatives,
   ConvNeXt-Tiny и EfficientNetV2-S. Прод-модель выбирается по результатам
   `05_model_selection` и фиксируется в `PRODUCTION.md`.

Из Python:

```python
from src.sv.config import ClassifierRun, DetectorRun
from src.sv.classifier import train_classifier
from src.sv.detector import train_detector

det = train_detector(DetectorRun(name="detector_final_v5_5", epochs=150, batch=2, amp=False, workers=0))
clf = train_classifier(ClassifierRun(name="classifier_final_v3_5", epochs=30, batch=8, amp=False, workers=2))
```

Имена, начинающиеся с `detector_final` / `classifier_final`, автоматически
копируют лучший чекпоинт в `weights/detector_final.pt` /
`weights/classifier_final.pt`.

## MLflow

Tracking — SQLite (`mlflow.db`), артефакты — `mlruns/`. Исторические run'ы
(включая leaky V5/V2) сохраняются для демонстрации выбора модели.

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

Каждый run логирует параметры, git-commit, `dataset_report.json`, метрики
эпох, test mAP / counting MAE или accuracy / macro F1, confusion matrix,
classification report и веса.

## Веб-приложение

```powershell
copy .env.example .env
docker compose up --build
```

* UI: `http://localhost:8000`
* Swagger: `http://localhost:8000/docs`
* Health: `http://localhost:8000/health`

Стартовый администратор: `admin@shelfvision.ru` / `admin12345`
(меняется через `.env`).

Функционал: загрузка одного фото, нескольких фото, ZIP и серверной папки;
дерево папок; счётчики по брендам; статистика; PDF/XLSX-отчёты; роли
`admin` / `manager` / `operator`; аудит и JSON-логи; удаление батчей;
аннотированные изображения.

Для локального запуска нужен PostgreSQL и `DATABASE_URL`:

```powershell
uvicorn app.main:app --reload
```
