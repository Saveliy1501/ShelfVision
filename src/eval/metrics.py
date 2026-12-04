"""Единые метрики детекции на numpy (без pycocotools).

Формат данных:
* gt_by_image[image_id]   -> np.ndarray (N, 5): [x1, y1, x2, y2, class]
* pred_by_image[image_id] -> np.ndarray (M, 6): [x1, y1, x2, y2, score, class]

Координаты абсолютные (пиксели). mAP считается в стиле COCO: AP по каждому
классу, усреднение по IoU-порогам 0.5:0.05:0.95. Классы без GT исключаются.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

DEFAULT_IOU_THRESHOLDS = tuple(np.arange(0.5, 1.0, 0.05).round(2))


def xywhn_to_xyxy(boxes, width: float, height: float) -> np.ndarray:
    """Нормированные YOLO-боксы (cx, cy, w, h) -> абсолютные (x1, y1, x2, y2)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if boxes.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    cx, cy, w, h = boxes.T
    return np.stack(
        [
            (cx - w / 2.0) * width,
            (cy - h / 2.0) * height,
            (cx + w / 2.0) * width,
            (cy + h / 2.0) * height,
        ],
        axis=1,
    )


def xywh_to_xyxy(boxes) -> np.ndarray:
    """Абсолютные боксы (x, y, w, h) -> (x1, y1, x2, y2)."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    if boxes.size == 0:
        return np.zeros((0, 4), dtype=np.float64)
    x, y, w, h = boxes.T
    return np.stack([x, y, x + w, y + h], axis=1)


def box_iou(boxes1, boxes2) -> np.ndarray:
    """Матрица IoU размера (N, M)."""
    b1 = np.asarray(boxes1, dtype=np.float64).reshape(-1, 4)
    b2 = np.asarray(boxes2, dtype=np.float64).reshape(-1, 4)
    if len(b1) == 0 or len(b2) == 0:
        return np.zeros((len(b1), len(b2)), dtype=np.float64)

    area1 = np.clip(b1[:, 2] - b1[:, 0], 0, None) * np.clip(b1[:, 3] - b1[:, 1], 0, None)
    area2 = np.clip(b2[:, 2] - b2[:, 0], 0, None) * np.clip(b2[:, 3] - b2[:, 1], 0, None)

    inter_x1 = np.maximum(b1[:, None, 0], b2[None, :, 0])
    inter_y1 = np.maximum(b1[:, None, 1], b2[None, :, 1])
    inter_x2 = np.minimum(b1[:, None, 2], b2[None, :, 2])
    inter_y2 = np.minimum(b1[:, None, 3], b2[None, :, 3])

    inter = np.clip(inter_x2 - inter_x1, 0, None) * np.clip(inter_y2 - inter_y1, 0, None)
    union = area1[:, None] + area2[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def compute_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """Average Precision (all-point interpolation)."""
    if recall.size == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _empty_gt() -> np.ndarray:
    return np.zeros((0, 5), dtype=np.float64)


def _empty_pred() -> np.ndarray:
    return np.zeros((0, 6), dtype=np.float64)


def _gt_for_class(gt: np.ndarray, class_id: int) -> np.ndarray:
    return gt[gt[:, 4].astype(int) == class_id] if len(gt) else gt


def _pred_for_class(pred: np.ndarray, class_id: int) -> np.ndarray:
    return pred[pred[:, 5].astype(int) == class_id] if len(pred) else pred


def _match_class(
    gt_by_image: Mapping[str, np.ndarray],
    pred_by_image: Mapping[str, np.ndarray],
    class_id: int,
    keys: Sequence[str],
    iou_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Собирает scores/TP по всем изображениям для класса при заданном IoU."""
    scores: List[np.ndarray] = []
    true_positives: List[np.ndarray] = []
    num_gt = 0

    for key in keys:
        gt = np.asarray(gt_by_image.get(key, _empty_gt()), dtype=np.float64).reshape(-1, 5)
        pred = np.asarray(pred_by_image.get(key, _empty_pred()), dtype=np.float64).reshape(-1, 6)
        gt_cls = _gt_for_class(gt, class_id)
        pred_cls = _pred_for_class(pred, class_id)
        num_gt += len(gt_cls)

        if len(pred_cls) == 0:
            continue

        pred_cls = pred_cls[np.argsort(-pred_cls[:, 4])]
        ious = box_iou(pred_cls[:, :4], gt_cls[:, :4]) if len(gt_cls) else np.zeros((len(pred_cls), 0))
        matched = np.zeros(len(gt_cls), dtype=bool)
        tp = np.zeros(len(pred_cls), dtype=np.float64)
        for index in range(len(pred_cls)):
            if ious.shape[1] == 0:
                continue
            best_gt = int(ious[index].argmax())
            if ious[index, best_gt] >= iou_threshold and not matched[best_gt]:
                matched[best_gt] = True
                tp[index] = 1.0
        scores.append(pred_cls[:, 4])
        true_positives.append(tp)

    if not scores:
        return np.zeros(0), np.zeros(0), num_gt

    scores_cat = np.concatenate(scores)
    tp_cat = np.concatenate(true_positives)
    order = np.argsort(-scores_cat)
    tp_cat = tp_cat[order]
    cum_tp = np.cumsum(tp_cat)
    cum_fp = np.cumsum(1.0 - tp_cat)
    recall = cum_tp / max(num_gt, 1)
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    return recall, precision, num_gt


def detection_counts_at_iou(
    gt_by_image: Mapping[str, np.ndarray],
    pred_by_image: Mapping[str, np.ndarray],
    iou_threshold: float = 0.5,
    num_classes: Optional[int] = None,
) -> Dict[str, float]:
    """TP/FP/FN и precision/recall/F1 при фиксированном IoU (micro по классам).

    Используется для выбора модели по критерию «бокс найден и он верный»,
    без требования точной локализации (IoU 0.5 достаточно).
    """
    keys = sorted(set(gt_by_image) | set(pred_by_image))
    observed: set[int] = set()
    for arr in gt_by_image.values():
        arr = np.asarray(arr, dtype=np.float64).reshape(-1, 5)
        if len(arr):
            observed.update(int(c) for c in arr[:, 4])
    for arr in pred_by_image.values():
        arr = np.asarray(arr, dtype=np.float64).reshape(-1, 6)
        if len(arr):
            observed.update(int(c) for c in arr[:, 5])
    class_ids = list(range(int(num_classes))) if num_classes is not None else sorted(observed)

    total_tp = 0
    total_fp = 0
    total_fn = 0
    for class_id in class_ids:
        for key in keys:
            gt = np.asarray(gt_by_image.get(key, _empty_gt()), dtype=np.float64).reshape(-1, 5)
            pred = np.asarray(
                pred_by_image.get(key, _empty_pred()), dtype=np.float64
            ).reshape(-1, 6)
            gt_cls = _gt_for_class(gt, class_id)
            pred_cls = _pred_for_class(pred, class_id)
            if len(gt_cls) == 0 and len(pred_cls) == 0:
                continue
            pred_cls = pred_cls[np.argsort(-pred_cls[:, 4])] if len(pred_cls) else pred_cls
            matched = np.zeros(len(gt_cls), dtype=bool)
            tp = 0
            fp = 0
            if len(pred_cls):
                ious = (
                    box_iou(pred_cls[:, :4], gt_cls[:, :4])
                    if len(gt_cls)
                    else np.zeros((len(pred_cls), 0), dtype=np.float64)
                )
                for index in range(len(pred_cls)):
                    if ious.shape[1] == 0:
                        fp += 1
                        continue
                    best_gt = int(ious[index].argmax())
                    if ious[index, best_gt] >= iou_threshold and not matched[best_gt]:
                        matched[best_gt] = True
                        tp += 1
                    else:
                        fp += 1
            total_tp += tp
            total_fp += fp
            total_fn += int(len(gt_cls) - matched.sum())

    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {
        "tp": float(total_tp),
        "fp": float(total_fp),
        "fn": float(total_fn),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def evaluate_map(
    gt_by_image: Mapping[str, np.ndarray],
    pred_by_image: Mapping[str, np.ndarray],
    num_classes: Optional[int] = None,
    iou_thresholds: Iterable[float] = DEFAULT_IOU_THRESHOLDS,
) -> Dict[str, object]:
    """Считает mAP50, mAP50-95, per-class AP и precision/recall/F1 при IoU 0.5."""
    iou_thresholds = [float(t) for t in iou_thresholds]
    keys = sorted(set(gt_by_image) | set(pred_by_image))

    observed: set[int] = set()
    for arr in gt_by_image.values():
        arr = np.asarray(arr, dtype=np.float64).reshape(-1, 5)
        if len(arr):
            observed.update(int(c) for c in arr[:, 4])
    for arr in pred_by_image.values():
        arr = np.asarray(arr, dtype=np.float64).reshape(-1, 6)
        if len(arr):
            observed.update(int(c) for c in arr[:, 5])

    class_ids = list(range(int(num_classes))) if num_classes is not None else sorted(observed)

    per_class_50: Dict[str, float] = {}
    per_class_5095: Dict[str, float] = {}

    for class_id in class_ids:
        ap_by_threshold: List[float] = []
        num_gt = 0
        for threshold in iou_thresholds:
            recall, precision, num_gt = _match_class(
                gt_by_image, pred_by_image, class_id, keys, threshold
            )
            ap_by_threshold.append(compute_ap(recall, precision))
        if num_gt == 0:
            continue
        per_class_50[str(class_id)] = ap_by_threshold[0]
        per_class_5095[str(class_id)] = float(np.mean(ap_by_threshold))

    map50 = float(np.mean(list(per_class_50.values()))) if per_class_50 else 0.0
    map5095 = float(np.mean(list(per_class_5095.values()))) if per_class_5095 else 0.0
    counts = detection_counts_at_iou(
        gt_by_image, pred_by_image, iou_threshold=0.5, num_classes=num_classes
    )

    return {
        "mAP50": map50,
        "mAP50-95": map5095,
        "per_class_AP50": per_class_50,
        "per_class_AP50-95": per_class_5095,
        "precision@0.5": counts["precision"],
        "recall@0.5": counts["recall"],
        "f1@0.5": counts["f1"],
        "tp@0.5": counts["tp"],
        "fp@0.5": counts["fp"],
        "fn@0.5": counts["fn"],
        "num_images": len(keys),
    }
