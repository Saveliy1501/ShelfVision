# ShelfVision Production

- **Версия:** `prod-v1.0.0`
- **Дата:** `2026-12-08`
- **Статус:** финальная прод-связка

## Модели

### Детектор

- **Архитектура:** YOLO11s
- **MLflow run:** `detector_final_v5_5`
- **MLflow run ID:** `6ff29ade702b40e997b69cffb9a36cfc`
- **Датасет:** `D:\ShelfVision\DatasetV5.5`
- **Класс:** `Our_brand`
- **Веса:** `weights/detector_final.pt`
- **SHA-256:** `5D1B0C569C567CB50B8335C6E9E82607BCA5666212390006E00759CD7CF05C40`

Метрики на test:

| Метрика | Значение |
|---|---:|
| mAP50 | `0.9449` |
| mAP50-95 | `0.5537` |
| precision | `0.9115` |
| recall | `0.8977` |
| counting MAE | `1.833` |
| counting exact match | `0.5889` |

### Классификатор

- **Архитектура:** EfficientNetV2-S
- **MLflow run:** `efficientnet_v2_s_v3_5`
- **MLflow run ID:** `7a197ef0e9734dfb9ea5402c4662ee51`
- **Датасет:** `D:\ShelfVision\DatasetClassificationV3.5`
- **Классы:** 11 брендов, без `Background`
- **Веса:** `weights/classifier_final.pt`
- **SHA-256:** `0B4DE8043D6A6DB82FCB716C81CE628BDCEE90A0DCD605E8ED316A9A2FF25FD1`

Метрики на test:

| Метрика | Значение |
|---|---:|
| accuracy | `0.9980` |
| balanced accuracy | `0.9978` |
| macro F1 | `0.9978` |
| top-3 accuracy | `1.0` |

## Runtime-конфиг

```env
DETECTOR_WEIGHTS=/app/weights/detector_final.pt
CLASSIFIER_WEIGHTS=/app/weights/classifier_final.pt

DETECTOR_CONF=0.20
DETECTOR_IOU=0.70
DETECTOR_IMGSZ=640
DETECTOR_DEDUPE_IOU=0.50
DETECTOR_CONTAINMENT=0.60
MAX_DETECTIONS=500

CROP_SIZE=512
CLASSIFIER_BATCH_SIZE=16
BRAND_CONFIDENCE=0.50
BRAND_MARGIN=0.01
```

## Резервные веса

- `weights/detector_final_v5.pt` — старый детектор V5.
- `weights/classifier_final_v2.pt` — старый ConvNeXt V2.
- `weights/classifier_final_v3_5.pt` — ConvNeXt V3.5.
- `weights/detector_final_v5_5.pt` — копия текущего детектора V5.5.

## Что не вошло в прод

- Классификатор с классом `Background` (ConvNeXt/EfficientNet) не вошёл:
  на реальных кропах детектора он отклонял настоящие товары.
- Подробности и метрики: `notebooks/05_model_selection.ipynb`.

## Важно

Веса, `.env`, `runs/`, `mlruns/` и `mlflow.db` не хранятся в git.
Физически `runs/` и `mlruns/` лежат на `D:\ShelfVision`; в проекте — junction-ссылки.
Воспроизводимость фиксируется этим файлом, MLflow run ID и SHA-256 весов.
