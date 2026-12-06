"""Оценка детекции: извлечение метрик Ultralytics и валидация модели."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .counting import (
    evaluate_counting,
    gt_counts_from_labels_dir,
    prediction_counts,
)


def safe_metric_key(key: str) -> str:
    """Приводит имя метрики к допустимому для MLflow виду."""
    key = str(key).strip().replace("(", "_").replace(")", "")
    key = re.sub(r"[^A-Za-z0-9_./-]+", "_", key)
    return key.strip("_") or "metric"


def _as_floats(values) -> List[float]:
    if values is None:
        return []
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "numpy"):
        values = values.numpy()
    try:
        return [float(v) for v in values]
    except TypeError:
        return []


def extract_detection_metrics(results: Any) -> Dict[str, float]:
    """Достаёт скалярные метрики, per-class AP и скорости из результата val()."""
    metrics: Dict[str, float] = {}

    results_dict = getattr(results, "results_dict", None) or {}
    for key, value in results_dict.items():
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            safe_key = safe_metric_key(key)
            metrics[safe_key] = float(value)

            # Ultralytics отдаёт ключи вида ``metrics/mAP50-95(B)``.
            # Добавляем короткие алиасы, чтобы ими было удобно пользоваться
            # в ноутбуках и сводках матрицы экспериментов.
            lower = safe_key.lower()
            if "map50-95" in lower:
                metrics.setdefault("mAP50-95", float(value))
            elif "map50" in lower:
                metrics.setdefault("mAP50", float(value))
            elif "precision" in lower:
                metrics.setdefault("precision", float(value))
            elif "recall" in lower:
                metrics.setdefault("recall", float(value))
            elif lower == "fitness" or lower.endswith("/fitness"):
                metrics.setdefault("fitness", float(value))

    names = getattr(results, "names", {}) or {}
    box = getattr(results, "box", None)
    maps = getattr(box, "maps", None) if box is not None else None
    for index, ap in enumerate(_as_floats(maps)):
        if isinstance(names, dict):
            name = names.get(index, str(index))
        else:
            name = names[index] if index < len(names) else str(index)
        metrics[f"eval/mAP50-95_{safe_metric_key(str(name))}"] = ap

    speed = getattr(results, "speed", None) or {}
    for key, value in speed.items():
        if isinstance(value, (int, float)):
            metrics[f"speed/{safe_metric_key(str(key))}_ms"] = float(value)

    if "precision" in metrics and "recall" in metrics:
        precision = float(metrics["precision"])
        recall = float(metrics["recall"])
        metrics.setdefault(
            "f1",
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0,
        )

    return metrics


def validate_detector(
    model: Any,
    data_yaml: str | Path,
    imgsz: int = 640,
    device: str = "0",
    conf: float = 0.001,
    iou: float = 0.6,
    verbose: bool = False,
    split: str = "val",
    amp: bool = False,
    workers: int = 0,
    batch: int = 1,
    plots: bool = False,
) -> Tuple[Dict[str, float], Any]:
    """Запускает model.val() и возвращает (метрики, результаты).

    Ultralytics знает только ключи ``train/val/test`` из data.yaml, поэтому
    ``valid`` (имя каталога Roboflow) маппится в ``val``.
    """
    ultralytics_split = "val" if split in {"val", "valid"} else split
    results = model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        device=device,
        conf=conf,
        iou=iou,
        split=ultralytics_split,
        verbose=verbose,
        amp=amp,
        workers=workers,
        batch=batch,
        plots=plots,
    )
    return extract_detection_metrics(results), results


def predict_images(
    model: Any,
    source: str | Path,
    imgsz: int = 640,
    device: str = "0",
    conf: float = 0.25,
    iou: float = 0.6,
    max_det: int = 300,
) -> List[Any]:
    """Предсказания для каталога/файла. Возвращает list[Results]."""
    return model.predict(
        source=str(source),
        imgsz=imgsz,
        device=device,
        conf=conf,
        iou=iou,
        max_det=max_det,
        save=False,
        stream=False,
        verbose=False,
    )


def evaluate_counting_split(
    model: Any,
    dataset_dir: str | Path,
    split: str = "valid",
    imgsz: int = 640,
    device: str = "0",
    conf: float = 0.25,
    iou: float = 0.6,
    class_filter: Optional[int] = None,
    max_det: int = 300,
) -> Dict[str, object]:
    """Считает метрики подсчёта фейсингов на сплите (pred vs GT)."""
    from ..dataset.yolo import resolve_split_dirs

    images_dir, labels_dir = resolve_split_dirs(dataset_dir, split)
    if images_dir is None or labels_dir is None:
        raise FileNotFoundError(f"Не найдены images/labels для сплита '{split}' в {dataset_dir}")

    gt_counts = gt_counts_from_labels_dir(labels_dir, class_filter=class_filter)
    results = predict_images(
        model,
        images_dir,
        imgsz=imgsz,
        device=device,
        conf=conf,
        iou=iou,
        max_det=max_det,
    )
    pred_counts = prediction_counts(results, class_filter=class_filter, conf=0.0)
    return evaluate_counting(gt_counts, pred_counts)
