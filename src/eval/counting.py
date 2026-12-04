"""Оценка подсчёта фейсингов.

Фейсинг = один товар лицевой стороной к покупателю; 3 товара в ряд = 3 фейсинга.
Счётчик фейсингов = число боксов на изображении, поэтому сравниваем число
предсказанных и размеченных боксов по каждому фото.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence


@dataclass
class CountingMetrics:
    mae: float = 0.0
    rmse: float = 0.0
    exact_match: float = 0.0
    bias: float = 0.0
    overcount_rate: float = 0.0
    undercount_rate: float = 0.0
    num_images: int = 0
    total_gt: int = 0
    total_pred: int = 0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def count_metrics(
    gt_counts: Sequence[float], pred_counts: Sequence[float]
) -> CountingMetrics:
    """Считает метрики по последовательностям счётчиков (одинаковой длины)."""
    if len(gt_counts) != len(pred_counts):
        raise ValueError("gt_counts и pred_counts должны быть одной длины")
    n = len(gt_counts)
    if n == 0:
        return CountingMetrics()

    diffs = [float(pred) - float(gt) for gt, pred in zip(gt_counts, pred_counts)]
    abs_diffs = [abs(d) for d in diffs]
    sq_diffs = [d * d for d in diffs]

    return CountingMetrics(
        mae=sum(abs_diffs) / n,
        rmse=math.sqrt(sum(sq_diffs) / n),
        exact_match=sum(1 for d in diffs if d == 0) / n,
        bias=sum(diffs) / n,
        overcount_rate=sum(1 for d in diffs if d > 0) / n,
        undercount_rate=sum(1 for d in diffs if d < 0) / n,
        num_images=n,
        total_gt=int(sum(gt_counts)),
        total_pred=int(sum(pred_counts)),
    )


def count_labels_file(label_path: str | Path, class_filter: Optional[int] = None) -> int:
    """Число боксов в одном YOLO-лейбле (опционально только заданного класса)."""
    path = Path(label_path)
    if not path.exists():
        return 0
    total = 0
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        if class_filter is not None:
            try:
                if int(float(parts[0])) != class_filter:
                    continue
            except ValueError:
                continue
        total += 1
    return total


def gt_counts_from_labels_dir(
    labels_dir: str | Path, class_filter: Optional[int] = None
) -> Dict[str, int]:
    """Счётчики GT по всем лейблам каталога. Ключ — stem изображения."""
    labels_dir = Path(labels_dir)
    counts: Dict[str, int] = {}
    if not labels_dir.is_dir():
        return counts
    for label_path in sorted(labels_dir.glob("*.txt")):
        counts[label_path.stem] = count_labels_file(label_path, class_filter)
    return counts


def _to_list(values) -> List[float]:
    """Аккуратно приводит torch-тензор / numpy-массив / список к list[float]."""
    if values is None:
        return []
    if hasattr(values, "cpu"):
        values = values.cpu()
    if hasattr(values, "numpy"):
        values = values.numpy()
    return [float(v) for v in values]


def prediction_counts(
    results: Sequence[object],
    class_filter: Optional[int] = None,
    conf: float = 0.0,
) -> Dict[str, int]:
    """Счётчики предсказаний из результатов Ultralytics (list[Results])."""
    counts: Dict[str, int] = {}
    for result in results:
        stem = Path(str(getattr(result, "path", ""))).stem
        boxes = getattr(result, "boxes", None)
        total = 0
        if boxes is not None and len(boxes) > 0:
            classes = _to_list(getattr(boxes, "cls", None))
            confidences = _to_list(getattr(boxes, "conf", None))
            for cls, score in zip(classes, confidences):
                if score < conf:
                    continue
                if class_filter is not None and int(cls) != class_filter:
                    continue
                total += 1
        counts[stem] = total
    return counts


def evaluate_counting(
    gt_counts: Mapping[str, int], pred_counts: Mapping[str, int]
) -> Dict[str, object]:
    """Сравнивает GT и предсказанные счётчики по общим изображениям.

    Возвращает метрики и разбивку по изображениям.
    """
    keys = sorted(set(gt_counts) | set(pred_counts))
    gt_series = [int(gt_counts.get(key, 0)) for key in keys]
    pred_series = [int(pred_counts.get(key, 0)) for key in keys]
    metrics = count_metrics(gt_series, pred_series)
    per_image = [
        {
            "image": key,
            "gt": int(gt_counts.get(key, 0)),
            "pred": int(pred_counts.get(key, 0)),
            "diff": int(pred_counts.get(key, 0)) - int(gt_counts.get(key, 0)),
        }
        for key in keys
    ]
    return {"metrics": metrics.to_dict(), "per_image": per_image}


def threshold_sweep(
    gt_counts: Mapping[str, int],
    predictions_by_conf: Mapping[float, Mapping[str, int]],
) -> List[Dict[str, object]]:
    """Метрики подсчёта для набора порогов уверенности (выбор рабочей точки)."""
    rows: List[Dict[str, object]] = []
    for conf in sorted(predictions_by_conf):
        result = evaluate_counting(gt_counts, predictions_by_conf[conf])
        rows.append({"conf": float(conf), **result["metrics"]})
    return rows
