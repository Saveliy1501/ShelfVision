"""Детектор фейсингов: обучение, валидация, подсчёт."""
from __future__ import annotations

import json
import random
import shutil
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from . import tracking
from .config import DetectorRun, WEIGHTS_DIR, resolve_path
from .data import counting_metrics, gt_counts, validate_detector, write_data_yaml


def _json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _count_predictions(model, images: list[Path], device: str, conf: float = 0.25, iou: float = 0.5) -> Dict[str, int]:
    result: Dict[str, int] = {}
    for image_path in images:
        prediction = model.predict(
            source=str(image_path),
            conf=conf,
            iou=iou,
            device=device,
            verbose=False,
            stream=False,
        )
        boxes = prediction[0].boxes if prediction else None
        result[image_path.stem] = int(len(boxes)) if boxes is not None else 0
    return result


def train_detector(
    run: DetectorRun,
    experiment_name: str = "shelfvision-detector",
    tracking_dir: str | Path = "mlruns",
    run_name: Optional[str] = None,
) -> Dict[str, Any]:
    from ultralytics import YOLO

    random.seed(run.seed)
    np.random.seed(run.seed)
    data_root = resolve_path(run.data_root)
    report = validate_detector(data_root, run.class_names)
    data_yaml = write_data_yaml(data_root, run.class_names)
    save_root = resolve_path(run.project)
    model_path = resolve_path(run.init_weights or run.model)
    if not model_path.exists():
        raise FileNotFoundError(model_path)

    tracking.setup(experiment_name, tracking_dir)
    import mlflow

    with mlflow.start_run(run_name=run_name or run.name) as active:
        mlflow.set_tags(
            {
                "detector.model": run.model,
                "detector.init_weights": str(model_path),
                "dataset.name": run.dataset_name,
                "dataset.version": run.dataset_version,
            }
        )
        commit = tracking.git_commit()
        if commit:
            mlflow.set_tag("git.commit", commit)
        tracking.params(run.to_dict())
        tracking.dictionary(report.to_dict(), "dataset_report.json")
        tracking.artifact(data_yaml)

        model = YOLO(str(model_path))
        start = time.perf_counter()
        model.train(
            data=str(data_yaml),
            epochs=run.epochs,
            batch=run.batch,
            imgsz=run.imgsz,
            device=run.device,
            amp=run.amp,
            workers=run.workers,
            patience=run.patience,
            project=str(save_root),
            name=run.name,
            exist_ok=True,
            seed=run.seed,
            plots=True,
            verbose=True,
            close_mosaic=10,
            **run.augment,
        )
        train_time = time.perf_counter() - start
        run_dir = save_root / run.name
        best_path = run_dir / "weights" / "best.pt"
        last_path = run_dir / "weights" / "last.pt"
        if not best_path.exists():
            raise FileNotFoundError(best_path)

        best = YOLO(str(best_path))
        val = best.val(
            data=str(data_yaml),
            split="test",
            imgsz=run.imgsz,
            batch=run.batch,
            device=run.device,
            conf=0.001,
            iou=0.6,
            plots=True,
            verbose=True,
        )
        box = val.box
        metrics = {
            "precision": float(box.mp or 0.0),
            "recall": float(box.mr or 0.0),
            "map50": float(box.map50 or 0.0),
            "map50_95": float(box.map or 0.0),
            "train_seconds": float(train_time),
        }
        speed = getattr(val, "speed", {}) or {}
        for key, value in speed.items():
            metrics[f"speed_{key}_ms"] = float(value)

        test_images = sorted((data_root / "test" / "images").glob("*"))
        test_images = [p for p in test_images if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]
        gt = gt_counts(data_root / "test" / "labels")
        pred = _count_predictions(best, test_images, run.device)
        count = counting_metrics(gt, pred)
        _json(count, run_dir / "counting_metrics.json")
        _json({"gt": gt, "pred": pred}, run_dir / "counting_predictions.json")
        _json(metrics, run_dir / "metrics.json")

        tracking.metrics({f"test/{key}": value for key, value in metrics.items()})
        tracking.metrics({f"counting/{key}": value for key, value in count.items()})
        for filename in (
            "dataset_report.json",
            "metrics.json",
            "counting_metrics.json",
            "counting_predictions.json",
            "data.yaml",
            "results.csv",
            "args.yaml",
            "confusion_matrix.png",
            "confusion_matrix_normalized.png",
            "val_batch0_pred.jpg",
        ):
            tracking.artifact(run_dir / filename)
        tracking.artifact(best_path, "weights")
        tracking.artifact(last_path, "weights")

        promoted = None
        if run.name.startswith("detector_final"):
            promoted = WEIGHTS_DIR / "detector_final.pt"
            promoted.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_path, promoted)
            tracking.artifact(promoted, "promoted")
        summary = {
            "run_id": active.info.run_id,
            "save_dir": str(run_dir),
            "best_weights": str(best_path),
            "promoted_weights": str(promoted) if promoted else None,
            "metrics": metrics,
            "counting": count,
            "dataset": report.to_dict(),
        }
        _json(summary, run_dir / "experiment_summary.json")
        tracking.dictionary(summary, "experiment_summary.json")
        return summary
