"""Свип детектора + классификатора на test split."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import numpy as np

from .data import IMAGE_EXT, counting_metrics, gt_counts
from .hard_negatives import _read_boxes
from .inference import ShelfVisionPipeline
from .tune_detector import _match


def sweep_pipeline(
    data_root: str | Path,
    detector_weights: str | Path,
    classifier_weights: str | Path,
    imgsz_values: List[int],
    detector_confs: List[float],
    brand_confs: List[float],
    brand_margins: List[float],
    detector_iou: float = 0.7,
    device: str = "cuda",
    output: str | Path = "artifacts/pipeline_sweep.csv",
) -> List[Dict[str, float]]:
    root = Path(data_root)
    images = sorted(p for p in (root / "test" / "images").iterdir() if p.suffix.lower() in IMAGE_EXT)
    labels_dir = root / "test" / "labels"
    gt_counts_by_stem = gt_counts(labels_dir)
    rows: List[Dict[str, float]] = []

    for imgsz in imgsz_values:
        print("pipeline imgsz=", imgsz, flush=True)
        pipe = ShelfVisionPipeline(
            detector_weights,
            classifier_weights,
            device=device,
            confidence=min(detector_confs),
            iou=detector_iou,
            imgsz=imgsz,
            brand_confidence=0.0,
            brand_margin=0.0,
            dedupe_iou=0.5,
            containment_threshold=0.6,
        )
        records = []
        for image_path in images:
            result = pipe.predict_image(image_path)
            with __import__("PIL").Image.open(image_path) as image:
                width, height = image.size
            gt = _read_boxes(labels_dir / f"{image_path.stem}.txt", width, height)
            records.append(
                {
                    "stem": image_path.stem,
                    "gt": gt,
                    "gt_count": int(gt_counts_by_stem.get(image_path.stem, 0)),
                    "detections": result["detections"],
                }
            )
        for detector_conf in detector_confs:
            for brand_conf in brand_confs:
                for margin_threshold in brand_margins:
                    tp = fp = fn = 0
                    empty_fp = 0
                    pred_counts: Dict[str, int] = {}
                    for record in records:
                        accepted_boxes = []
                        accepted_scores = []
                        for detection in record["detections"]:
                            if detection["detector_confidence"] < detector_conf:
                                continue
                            if detection["confidence"] < brand_conf:
                                continue
                            if detection["margin"] < margin_threshold:
                                continue
                            accepted_boxes.append(detection["box"])
                            accepted_scores.append(detection["detector_confidence"])
                        boxes = np.asarray(accepted_boxes, dtype=np.float32)
                        scores = np.asarray(accepted_scores, dtype=np.float32)
                        pred_counts[record["stem"]] = len(boxes)
                        if record["gt_count"] == 0:
                            empty_fp += len(boxes)
                            continue
                        t, f, n = _match(boxes, scores, record["gt"])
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
                            "detector_iou": detector_iou,
                            "detector_conf": detector_conf,
                            "brand_conf": brand_conf,
                            "brand_margin": margin_threshold,
                            "precision": precision,
                            "recall": recall,
                            "f1": f1,
                            "tp": tp,
                            "fp": fp,
                            "fn": fn,
                            "empty_fp": empty_fp,
                            "count_mae": counting["mae"],
                            "count_exact": counting["exact_match"],
                        }
                    )
        del pipe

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
    parser.add_argument("--detector-weights", default="weights/detector_final_v5_5.pt")
    parser.add_argument("--classifier-weights", default="runs/classifier/efficientnet_v2_s_v3_5/best.pt")
    parser.add_argument("--imgsz", default="640,960")
    parser.add_argument("--detector-conf", default="0.03,0.05,0.08,0.12,0.20")
    parser.add_argument("--brand-conf", default="0.20,0.40,0.50,0.60")
    parser.add_argument("--brand-margin", default="0.01,0.05,0.10")
    parser.add_argument("--detector-iou", type=float, default=0.7)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default="artifacts/pipeline_sweep.csv")
    args = parser.parse_args()
    rows = sweep_pipeline(
        data_root=args.data_root,
        detector_weights=args.detector_weights,
        classifier_weights=args.classifier_weights,
        imgsz_values=[int(value) for value in args.imgsz.split(",")],
        detector_confs=[float(value) for value in args.detector_conf.split(",")],
        brand_confs=[float(value) for value in args.brand_conf.split(",")],
        brand_margins=[float(value) for value in args.brand_margin.split(",")],
        detector_iou=args.detector_iou,
        device=args.device,
        output=args.output,
    )
    best = max(rows, key=lambda row: row["f1"])
    print("best by F1:", best)


if __name__ == "__main__":
    main()
