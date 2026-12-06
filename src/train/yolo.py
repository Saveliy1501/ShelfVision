"""Обучение детекторов Ultralytics (YOLO / RT-DETR) с логированием в MLflow.

Поддерживает:
* инициализацию из COCO или из весов SKU-110K;
* разные режимы дообучения через ``freeze`` (полное, частичное, backbone);
* per-epoch метрики, финальную валидацию на val и test, подсчёт фейсингов;
* версионирование датасета в MLflow.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Optional

from .. import mlflow_utils
from ..config import PROJECT_ROOT, ExperimentConfig
from ..dataset.validate import validate_yolo_dataset
from ..dataset.versioning import log_dataset_to_active_run
from ..dataset.yolo import resolve_split_dirs
from ..eval.detection import (
    evaluate_counting_split,
    safe_metric_key,
    validate_detector,
)
from ..viz import log_training_previews, pick_preview_images
from ..weights import ensure_weight

_TRAIN_ARTIFACTS = [
    "results.csv",
    "results.png",
    "confusion_matrix.png",
    "confusion_matrix_normalized.png",
    "PR_curve.png",
    "P_curve.png",
    "R_curve.png",
    "F1_curve.png",
    "labels.jpg",
    "train_batch0.jpg",
]


def _require_ultralytics():
    try:
        from ultralytics import RTDETR, YOLO
        from ultralytics import settings as ultralytics_settings
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise ImportError(
            "ultralytics не установлен. Установите: pip install ultralytics"
        ) from exc
    if ultralytics_settings.get("mlflow"):
        ultralytics_settings.update({"mlflow": False})
    return YOLO, RTDETR


def _model_class(family: str, yolo_cls: Any, rtdetr_cls: Any) -> Any:
    return rtdetr_cls if str(family).lower() == "rtdetr" else yolo_cls


def resolve_model_source(cfg: ExperimentConfig) -> str:
    """Возвращает путь к базовым/инициализационным весам строго из ``weights/``."""
    init_weights = cfg.detector.init_weights
    if init_weights:
        path = ensure_weight(init_weights)
        if path is not None:
            return str(path)
        print(
            f"[warn] не удалось найти/скачать init_weights={init_weights}, "
            f"использую {cfg.detector.model}"
        )
    path = ensure_weight(cfg.detector.model)
    if path is not None:
        return str(path)
    print(
        f"[warn] не удалось найти/скачать model={cfg.detector.model}; "
        "Ultralytics попробует скачать её сам"
    )
    return cfg.detector.model


def _make_epoch_callback(mlflow: Any, model: Any, cfg: ExperimentConfig, previews: Any):
    def on_fit_epoch_end(trainer: Any) -> None:
        metrics = getattr(trainer, "metrics", None) or {}
        epoch = int(getattr(trainer, "epoch", 0)) + 1
        clean: Dict[str, float] = {}
        for key, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                clean[f"epoch/{safe_metric_key(str(key))}"] = float(value)
        optimizer = getattr(trainer, "optimizer", None)
        try:
            if optimizer is not None and optimizer.param_groups:
                clean["epoch/lr"] = float(optimizer.param_groups[0].get("lr", 0.0))
        except Exception:
            pass
        if clean:
            mlflow.log_metrics(clean, step=epoch)

        every = int(getattr(cfg.detector, "preview_every", 0) or 0)
        if (
            every > 0
            and epoch <= int(cfg.detector.epochs)
            and epoch % every == 0
            and previews
        ):
            save_dir = Path(
                getattr(trainer, "save_dir", cfg.detector.project)
            )
            predictor = {
                "family": cfg.detector.family,
                "model": model,
                "imgsz": cfg.detector.imgsz,
                "device": cfg.detector.device,
            }
            log_training_previews(
                mlflow,
                predictor,
                previews,
                save_dir / "previews",
                epoch=epoch,
                label=cfg.detector.name,
                conf=cfg.detector.count_conf,
                iou=cfg.detector.count_iou,
                max_det=cfg.detector.max_det,
            )

    return on_fit_epoch_end


def _log_training_artifacts(mlflow: Any, save_dir: Path) -> None:
    for name in _TRAIN_ARTIFACTS:
        path = save_dir / name
        if path.exists():
            mlflow.log_artifact(str(path), artifact_path="train")
    for name in ("best.pt", "last.pt"):
        path = save_dir / "weights" / name
        if path.exists():
            mlflow.log_artifact(str(path), artifact_path="weights")


def _save_counting_csv(counting: Dict[str, Any], path: Path) -> None:
    rows = counting.get("per_image") or []
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_detector(
    cfg: ExperimentConfig,
    data_yaml: Optional[str | Path] = None,
    experiment_name: str = "shelfvision-detector",
    tracking_dir: str | Path = "mlruns",
    run_name: Optional[str] = None,
    log_dataset: bool = True,
    eval_test: bool = True,
    run_counting: bool = True,
) -> Dict[str, Any]:
    """Обучает детектор по конфигу и возвращает сводку эксперимента."""
    YOLO, RTDETR = _require_ultralytics()
    model_cls = _model_class(cfg.detector.family, YOLO, RTDETR)
    data_yaml = Path(data_yaml) if data_yaml else cfg.data.data_yaml
    if not data_yaml.exists():
        raise FileNotFoundError(
            f"data.yaml не найден: {data_yaml}. Сначала соберите датасет (notebook 01)."
        )

    mlflow = mlflow_utils._require_mlflow()
    model_source = resolve_model_source(cfg)

    with mlflow_utils.start_run(
        cfg,
        run_name=run_name or cfg.name,
        tracking_dir=tracking_dir,
        experiment_name=experiment_name,
        extra_tags={
            "model.source": model_source,
            "detector.family": cfg.detector.family,
            "detector.model": cfg.detector.model,
            "detector.init_weights": cfg.detector.init_weights or "",
            "detector.freeze_mode": cfg.detector.freeze_mode,
        },
    ) as run:
        if log_dataset:
            try:
                report = validate_yolo_dataset(
                    cfg.data.dataset_dir,
                    cfg.data.splits(),
                    cfg.data.class_names,
                )
                log_dataset_to_active_run(cfg.data, report)
            except Exception as exc:
                print(f"[warn] не удалось залогировать версию датасета: {exc}")
        mlflow.log_artifact(str(data_yaml), artifact_path="dataset")

        model = model_cls(model_source)
        previews = pick_preview_images(
            cfg.data.dataset_dir,
            split=cfg.data.val_split,
            limit=int(getattr(cfg.detector, "preview_images", 2) or 0),
        )
        model.add_callback(
            "on_fit_epoch_end", _make_epoch_callback(mlflow, model, cfg, previews)
        )

        train_args = cfg.detector.to_ultralytics()
        train_args.update(cfg.augment.to_ultralytics())
        train_args["data"] = str(data_yaml)
        model.train(**train_args)

        fallback_dir = Path(cfg.detector.project)
        if not fallback_dir.is_absolute():
            fallback_dir = PROJECT_ROOT / fallback_dir
        save_dir = Path(
            getattr(
                getattr(model, "trainer", None),
                "save_dir",
                fallback_dir / cfg.detector.name,
            )
        )
        _log_training_artifacts(mlflow, save_dir)

        best_weights = save_dir / "weights" / "best.pt"
        eval_model = model
        if best_weights.exists():
            try:
                eval_model = model_cls(str(best_weights))
            except Exception:
                eval_model = model

        val_metrics, _ = validate_detector(
            eval_model,
            data_yaml,
            imgsz=cfg.detector.imgsz,
            device=cfg.detector.device,
            conf=cfg.detector.val_conf,
            split=cfg.data.val_split,
            batch=cfg.detector.batch,
        )
        mlflow_utils.log_metrics({f"final_val/{k}": v for k, v in val_metrics.items()})

        test_metrics: Dict[str, float] = {}
        if eval_test and cfg.data.test_split:
            test_metrics, _ = validate_detector(
                eval_model,
                data_yaml,
                imgsz=cfg.detector.imgsz,
                device=cfg.detector.device,
                conf=cfg.detector.val_conf,
                split=cfg.data.test_split,
                batch=cfg.detector.batch,
            )
            mlflow_utils.log_metrics(
                {f"final_test/{k}": v for k, v in test_metrics.items()}
            )

        counting: Optional[Dict[str, Any]] = None
        if run_counting:
            counting_split = cfg.data.test_split or cfg.data.val_split
            images_dir, _ = resolve_split_dirs(cfg.data.dataset_dir, counting_split)
            if images_dir is not None:
                counting = evaluate_counting_split(
                    eval_model,
                    cfg.data.dataset_dir,
                    split=counting_split,
                    imgsz=cfg.detector.imgsz,
                    device=cfg.detector.device,
                    conf=cfg.detector.count_conf,
                    iou=cfg.detector.count_iou,
                    max_det=cfg.detector.max_det,
                )
                numeric = {
                    f"counting/{key}": float(value)
                    for key, value in counting["metrics"].items()
                    if isinstance(value, (int, float)) and not isinstance(value, bool)
                }
                mlflow_utils.log_metrics(numeric)
                mlflow.log_dict(counting, "counting_test.json")
                counting_csv = save_dir / "counting_test.csv"
                _save_counting_csv(counting, counting_csv)
                if counting_csv.exists():
                    mlflow.log_artifact(str(counting_csv))

        summary = {
            "run_id": run.info.run_id,
            "save_dir": str(save_dir),
            "best_weights": str(best_weights) if best_weights.exists() else None,
            "model_source": model_source,
            "detection_metrics_val": val_metrics,
            "detection_metrics_test": test_metrics,
            "counting": counting,
            "data_yaml": str(data_yaml),
        }
        mlflow.log_dict(
            {
                key: value
                for key, value in summary.items()
                if key not in {"counting"}
            },
            "experiment_summary.json",
        )
        return summary



def _metrics_from_results_csv(save_dir: str | Path) -> Dict[str, float]:
    path = Path(save_dir) / "results.csv"
    if not path.exists():
        return {}
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    row = rows[-1]
    mapping = {
        "mAP50": "metrics/mAP50(B)",
        "mAP50-95": "metrics/mAP50-95(B)",
        "precision": "metrics/precision(B)",
        "recall": "metrics/recall(B)",
    }
    result: Dict[str, float] = {}
    for key, column in mapping.items():
        try:
            result[key] = float(row[column])
        except Exception:
            pass
    if "precision" in result and "recall" in result:
        p = result["precision"]
        r = result["recall"]
        result["f1"] = 2 * p * r / (p + r) if p + r else 0.0
    return result


def evaluate_detector_checkpoint(
    weights: str | Path,
    cfg: ExperimentConfig,
    data_yaml: str | Path,
    eval_test: bool = True,
    run_counting: bool = True,
) -> Dict[str, Any]:
    """??????????? ??? ????????? ???????? ??? ?????????? train."""
    YOLO, RTDETR = _require_ultralytics()
    model_cls = _model_class(cfg.detector.family, YOLO, RTDETR)
    data_yaml = Path(data_yaml)
    model = model_cls(str(weights))
    save_dir = Path(weights).parent.parent
    try:
        val_metrics, _ = validate_detector(
            model,
            data_yaml,
            imgsz=cfg.detector.imgsz,
            device=cfg.detector.device,
            conf=cfg.detector.val_conf,
            split=cfg.data.val_split,
            batch=1,
        )
    except Exception as exc:
        fallback = _metrics_from_results_csv(save_dir)
        return {
            "run_id": "",
            "save_dir": str(save_dir),
            "best_weights": str(weights),
            "model_source": str(weights),
            "detection_metrics_val": fallback,
            "detection_metrics_test": {},
            "counting": None,
            "data_yaml": str(data_yaml),
            "evaluation_error": str(exc),
        }
    test_metrics: Dict[str, float] = {}
    if eval_test and cfg.data.test_split:
        test_metrics, _ = validate_detector(
            model,
            data_yaml,
            imgsz=cfg.detector.imgsz,
            device=cfg.detector.device,
            conf=cfg.detector.val_conf,
            split=cfg.data.test_split,
            batch=1,
        )
    counting: Optional[Dict[str, Any]] = None
    save_dir = Path(weights).parent.parent
    if run_counting:
        counting_split = cfg.data.test_split or cfg.data.val_split
        images_dir, _ = resolve_split_dirs(cfg.data.dataset_dir, counting_split)
        if images_dir is not None:
            counting = evaluate_counting_split(
                model,
                cfg.data.dataset_dir,
                split=counting_split,
                imgsz=cfg.detector.imgsz,
                device=cfg.detector.device,
                conf=cfg.detector.count_conf,
                iou=cfg.detector.count_iou,
                max_det=cfg.detector.max_det,
            )
            _save_counting_csv(counting, save_dir / "counting_test.csv")
    return {
        "run_id": "",
        "save_dir": str(save_dir),
        "best_weights": str(weights),
        "model_source": str(weights),
        "detection_metrics_val": val_metrics,
        "detection_metrics_test": test_metrics,
        "counting": counting,
        "data_yaml": str(data_yaml),
    }
