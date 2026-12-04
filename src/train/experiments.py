"""Матрица экспериментов: несколько детекторов × несколько режимов дообучения."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .. import mlflow_utils
from ..config import (
    DataConfig,
    ExperimentConfig,
    HFDetrConfig,
    HFExperimentConfig,
    build_yolo_experiment,
)


def build_detector_matrix(
    data: Optional[DataConfig] = None,
    seed: int = 42,
    yolo_overrides: Optional[Dict[str, Any]] = None,
    detr_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, List[Any]]:
    """Единая полная матрица детекторов.

    YOLO11n/s (SKU-110K) × full/partial/backbone/aggressive,
    YOLO11n/s (COCO) × full/backbone,
    RT-DETR-L × full/backbone,
    HF DETR × full/decoder_only/backbone/lora (LoRA всегда включена).
    """
    data = data or DataConfig()
    yolo_common = dict(
        imgsz=640,
        workers=0,
        cache=False,
        amp=False,
        patience=10,
        preview_every=5,
        preview_images=2,
        seed=seed,
    )
    yolo_common.update(yolo_overrides or {})

    yolo_configs: List[ExperimentConfig] = []
    for detector, batch in (("yolo11n_sku110k", 4), ("yolo11s_sku110k", 2)):
        for mode in ("full", "partial", "backbone", "aggressive"):
            yolo_configs.append(
                build_yolo_experiment(
                    detector,
                    mode,
                    data=data,
                    epochs=40,
                    batch=batch,
                    name=f"{detector}__{mode}",
                    **yolo_common,
                )
            )
    for detector, batch in (("yolo11n_coco", 4), ("yolo11s_coco", 2)):
        for mode in ("full", "backbone"):
            yolo_configs.append(
                build_yolo_experiment(
                    detector,
                    mode,
                    data=data,
                    epochs=40,
                    batch=batch,
                    name=f"{detector}__{mode}",
                    **yolo_common,
                )
            )
    for mode in ("full", "backbone"):
        yolo_configs.append(
            build_yolo_experiment(
                "rtdetr_l_coco",
                mode,
                data=data,
                epochs=30,
                batch=1,
                name=f"rtdetr_l_coco__{mode}",
                **yolo_common,
            )
        )

    detr_common = dict(
        epochs=15,
        batch=1,
        grad_accum=8,
        imgsz=640,
        max_size=1066,
        grad_checkpointing=True,
        amp=False,
        workers=0,
        eval_every=1,
        skip_empty_train=True,
        preview_every=5,
        preview_images=2,
        seed=seed,
    )
    detr_common.update(detr_overrides or {})
    detr_modes = [
        {"tag": "full", "config": {"freeze_strategy": "none"}},
        {"tag": "decoder_only", "config": {"freeze_strategy": "decoder_only"}},
        {"tag": "backbone", "config": {"freeze_strategy": "backbone"}},
        {"tag": "lora", "config": {"lora": True}},
    ]
    detr_configs = hf_experiment_grid(
        ["is36e/detr-resnet-50-sku110k"],
        detr_modes,
        data=data,
        overrides=detr_common,
    )
    return {"yolo": yolo_configs, "detr": detr_configs}


def yolo_experiment_grid(
    detectors: Sequence[str],
    finetunes: Sequence[str],
    data: Optional[DataConfig] = None,
    epochs: Optional[int] = None,
    batch: Optional[int] = None,
    imgsz: Optional[int] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> List[ExperimentConfig]:
    """Собирает список конфигов для матрицы YOLO/RT-DETR."""
    data = data or DataConfig()
    configs: List[ExperimentConfig] = []
    for detector in detectors:
        for finetune in finetunes:
            extra = dict(overrides or {})
            if epochs is not None:
                extra["epochs"] = epochs
            if batch is not None:
                extra["batch"] = batch
            if imgsz is not None:
                extra["imgsz"] = imgsz
            configs.append(
                build_yolo_experiment(
                    detector_preset=detector,
                    finetune_preset=finetune,
                    data=data,
                    **extra,
                )
            )
    return configs


def _summary_row(name: str, summary: Dict[str, Any], cfg: ExperimentConfig) -> Dict[str, Any]:
    val = summary.get("detection_metrics_val") or {}
    test = summary.get("detection_metrics_test") or {}
    counting = summary.get("counting") or {}
    counting_metrics = counting.get("metrics") or {}
    return {
        "name": name,
        "family": cfg.detector.family,
        "detector": cfg.detector.model,
        "init_weights": cfg.detector.init_weights or "",
        "finetune": cfg.detector.freeze_mode,
        "freeze": cfg.detector.freeze,
        "epochs": cfg.detector.epochs,
        "batch": cfg.detector.batch,
        "imgsz": cfg.detector.imgsz,
        "run_id": summary.get("run_id", ""),
        "best_weights": summary.get("best_weights") or "",
        "val_mAP50": val.get("mAP50", ""),
        "val_mAP50-95": val.get("mAP50-95", ""),
        "test_mAP50": test.get("mAP50", ""),
        "test_mAP50-95": test.get("mAP50-95", ""),
        "test_precision50": test.get("precision", test.get("precision@0.5", "")),
        "test_recall50": test.get("recall", test.get("recall@0.5", "")),
        "test_f150": test.get("f1", test.get("f1@0.5", "")),
        "test_tp50": test.get("tp", test.get("tp@0.5", "")),
        "test_fp50": test.get("fp", test.get("fp@0.5", "")),
        "test_fn50": test.get("fn", test.get("fn@0.5", "")),
        "count_mae": counting_metrics.get("mae", ""),
        "count_rmse": counting_metrics.get("rmse", ""),
        "count_exact": counting_metrics.get("exact_match", ""),
        "count_bias": counting_metrics.get("bias", ""),
        "error": "",
    }


def _write_summary(rows: List[Dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_yolo_matrix(
    configs: Sequence[ExperimentConfig],
    experiment_name: str = "shelfvision-detector",
    matrix_experiment: str = "shelfvision-matrix",
    tracking_dir: str | Path = "mlruns",
    summary_path: str | Path = "artifacts/matrix_yolo.csv",
    continue_on_error: bool = True,
) -> List[Dict[str, Any]]:
    """Запускает матрицу YOLO/RT-DETR и сохраняет сводку."""
    from .yolo import train_detector

    rows: List[Dict[str, Any]] = []
    for cfg in configs:
        print(f"\n=== {cfg.name} ===")
        try:
            summary = train_detector(
                cfg,
                experiment_name=experiment_name,
                tracking_dir=tracking_dir,
                run_name=cfg.name,
            )
            rows.append(_summary_row(cfg.name, summary, cfg))
        except Exception as exc:
            if not continue_on_error:
                raise
            print(f"[error] {cfg.name}: {exc}")
            row = _summary_row(cfg.name, {}, cfg)
            row["error"] = str(exc)
            rows.append(row)

    path = _write_summary(rows, summary_path)
    _log_matrix_summary(rows, path, matrix_experiment, tracking_dir)
    return rows


def run_hf_matrix(
    configs: Sequence[HFExperimentConfig],
    experiment_name: str = "shelfvision-hf-detr",
    matrix_experiment: str = "shelfvision-matrix",
    tracking_dir: str | Path = "mlruns",
    summary_path: str | Path = "artifacts/matrix_hf_detr.csv",
    continue_on_error: bool = True,
) -> List[Dict[str, Any]]:
    """Запускает матрицу HF DETR и сохраняет сводку."""
    from .hf_detr import train_hf_detr

    rows: List[Dict[str, Any]] = []
    for cfg in configs:
        print(f"\n=== {cfg.name} ===")
        try:
            summary = train_hf_detr(
                cfg,
                experiment_name=experiment_name,
                tracking_dir=tracking_dir,
                run_name=cfg.name,
            )
            test = summary.get("test_metrics") or {}
            test_counting = summary.get("test_counting") or {}
            metrics = test_counting.get("metrics") or {}
            rows.append(
                {
                    "name": cfg.name,
                    "family": "hf_detr",
                    "model": cfg.model.model_name,
                    "finetune": "lora"
                    if cfg.model.lora
                    else ("full" if cfg.model.freeze_strategy == "none" else cfg.model.freeze_strategy),
                    "epochs": cfg.model.epochs,
                    "batch": cfg.model.batch,
                    "imgsz": cfg.model.imgsz,
                    "run_id": summary.get("run_id", ""),
                    "best_weights": summary.get("best_weights") or "",
                    "val_mAP50": (summary.get("val_metrics") or {}).get("mAP50", ""),
                    "val_mAP50-95": summary.get("best_mAP50-95", ""),
                    "test_mAP50": test.get("mAP50", ""),
                    "test_mAP50-95": test.get("mAP50-95", ""),
                    "test_precision50": test.get("precision@0.5", ""),
                    "test_recall50": test.get("recall@0.5", ""),
                    "test_f150": test.get("f1@0.5", ""),
                    "test_tp50": test.get("tp@0.5", ""),
                    "test_fp50": test.get("fp@0.5", ""),
                    "test_fn50": test.get("fn@0.5", ""),
                    "count_mae": metrics.get("mae", ""),
                    "count_rmse": metrics.get("rmse", ""),
                    "count_exact": metrics.get("exact_match", ""),
                    "count_bias": metrics.get("bias", ""),
                    "error": "",
                }
            )
        except Exception as exc:
            if not continue_on_error:
                raise
            print(f"[error] {cfg.name}: {exc}")
            rows.append(
                {
                    "name": cfg.name,
                    "family": "hf_detr",
                    "model": cfg.model.model_name,
                    "finetune": "lora"
                    if cfg.model.lora
                    else ("full" if cfg.model.freeze_strategy == "none" else cfg.model.freeze_strategy),
                    "error": str(exc),
                }
            )

    path = _write_summary(rows, summary_path)
    _log_matrix_summary(rows, path, matrix_experiment, tracking_dir)
    return rows


def _log_matrix_summary(
    rows: List[Dict[str, Any]],
    summary_path: Path,
    experiment_name: str,
    tracking_dir: str | Path,
) -> None:
    if not mlflow_utils.is_available():
        return
    mlflow = mlflow_utils._require_mlflow()
    mlflow_utils.setup_mlflow(
        tracking_dir=tracking_dir,
        experiment_name=experiment_name,
    )
    with mlflow.start_run(run_name="matrix-summary") as run:
        mlflow.log_dict({"rows": rows}, "matrix_summary.json")
        if summary_path.exists():
            mlflow.log_artifact(str(summary_path))
        ok = sum(1 for row in rows if not row.get("error"))
        mlflow_utils.log_metrics(
            {
                "matrix/experiments": float(len(rows)),
                "matrix/succeeded": float(ok),
                "matrix/failed": float(len(rows) - ok),
            }
        )
        return run.info.run_id


def hf_experiment_grid(
    model_names: Sequence[str],
    modes: Sequence[Dict[str, Any]],
    data: Optional[DataConfig] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> List[HFExperimentConfig]:
    """Собирает конфиги HF DETR: модели × режимы (full/freeze/lora)."""
    data = data or DataConfig()
    configs: List[HFExperimentConfig] = []
    for model_name in model_names:
        for mode in modes:
            model_kwargs = {
                "model_name": model_name,
                "name": f"{Path(model_name).name}_{mode.get('tag', 'full')}",
            }
            model_kwargs.update(mode.get("config", {}))
            model_kwargs.update(overrides or {})
            configs.append(
                HFExperimentConfig(
                    name=model_kwargs["name"],
                    data=data,
                    model=HFDetrConfig(**model_kwargs),
                    tags={
                        "detector.family": "hf_detr",
                        "detector.model": model_name,
                        "finetune.preset": str(mode.get("tag", "full")),
                    },
                )
            )
    return configs
