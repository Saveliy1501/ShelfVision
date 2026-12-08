"""Свип порогов детектора на test split."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from .data import IMAGE_EXT, counting_metrics, gt_counts
from .hard_negatives import _iou, _read_boxes
from .inference import dedupe_boxes


def _match(boxes: np.ndarray, scores: np.ndarray, gt: np.ndarray, iou_threshold: float = 0.5):
    used = set()
    tp = 0
    if len(gt):
        overlaps = _iou(boxes, gt)
        for index in np.argsort(scores)[::-1]:
            if overlaps.shape[1] == 0:
                break
            target = int(np.argmax(overlaps[index]))
            if target not in used and overlaps[index, target] >= iou_threshold:
                used.add(target)
                tp += 1
    return tp, len(boxes) - tp, len(gt) - tp


def sweep(
    data_root: str | Path,
    weights: str | Path,
    imgsz_values: List[int],
    iou_values: List[float],
    conf_values: List[float],
    device: str = "0",
    output: str | Path = "artifacts/detector_sweep.csv",
) -> List[Dict[str, float]]:
    from ultralytics import YOLO

    root = Path(data_root)
    images_dir = root / "test" / "images"
    labels_dir = root / "test" / "labels"
    images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)
    gt_by_stem = {
        p.stem: _read_boxes(labels_dir / f"{p.stem}.txt", *__import__("PIL").Image.open(p).size)
        for p in images
    }
    gt_counts_by_stem = gt_counts(labels_dir)
    model = YOLO(str(weights))
    rows: List[Dict[str, float]] = []

    for imgsz in imgsz_values:
        for iou in iou_values:
            print(f"predict imgsz={imgsz} iou={iou}", flush=True)
            predictions: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
            for image_path in images:
                result = model.predict(
                    source=str(image_path),
                    conf=0.01,
                    iou=iou,
                    imgsz=imgsz,
                    max_det=500,
                    device=device,
                    verbose=False,
                    stream=False,
                )[0]
                boxes = result.boxes
                if boxes is None:
                    predictions[image_path.stem] = (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32))
                    continue
                xyxy = boxes.xyxy.detach().cpu().numpy()
                scores = boxes.conf.detach().cpu().numpy()
                keep = dedupe_boxes(xyxy, scores, iou_threshold=0.5, containment_threshold=0.6)
                predictions[image_path.stem] = (xyxy[keep], scores[keep])

            for conf in conf_values:
                tp = fp = fn = 0
                pred_counts: Dict[str, int] = {}
                for image_path in images:
                    boxes, scores = predictions[image_path.stem]
                    mask = scores >= conf
                    selected_boxes, selected_scores = boxes[mask], scores[mask]
                    pred_counts[image_path.stem] = int(len(selected_boxes))
                    t, f, n = _match(selected_boxes, selected_scores, gt_by_stem[image_path.stem])
                    tp += t
                    fp += f
                    fn += n
                precision = tp / max(tp + fp, 1)
                recall = tp / max(tp + fn, 1)
                f1 = 2 * precision * recall / max(precision + recall, 1e-9)
                counting = counting_metrics(gt_counts_by_stem, pred_counts)
                rows.append(
                    {
                        "imgsz": imgsz,
                        "nms_iou": iou,
                        "conf": conf,
                        "precision": precision,
                        "recall": recall,
                        "f1": f1,
                        "tp": tp,
                        "fp": fp,
                        "fn": fn,
                        "count_mae": counting["mae"],
                        "count_rmse": counting["rmse"],
                        "count_exact": counting["exact_match"],
                        "count_bias": counting["bias"],
                    }
                )
                print(
                    f"conf={conf:.2f} P={precision:.4f} R={recall:.4f} "
                    f"F1={f1:.4f} FP={fp} MAE={counting['mae']:.3f}",
                    flush=True,
                )

    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("saved", path)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="D:/ShelfVision/DatasetV5.5")
    parser.add_argument("--weights", default="weights/detector_final_v5_5.pt")
    parser.add_argument("--imgsz", default="640,960")
    parser.add_argument("--iou", default="0.5,0.7")
    parser.add_argument("--conf", default="0.03,0.05,0.08,0.12,0.20,0.25")
    parser.add_argument("--device", default="0")
    parser.add_argument("--output", default="artifacts/detector_sweep.csv")
    args = parser.parse_args()
    rows = sweep(
        data_root=args.data_root,
        weights=args.weights,
        imgsz_values=[int(value) for value in args.imgsz.split(",")],
        iou_values=[float(value) for value in args.iou.split(",")],
        conf_values=[float(value) for value in args.conf.split(",")],
        device=args.device,
        output=args.output,
    )
    best = max(rows, key=lambda row: row["f1"])
    print("best by F1:", json.dumps(best, ensure_ascii=False))


if __name__ == "__main__":
    main()
