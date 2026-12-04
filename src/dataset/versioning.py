"""Версионирование готового YOLO-датасета и регистрация в MLflow.

Датасет лежит на диске D как есть: ``D:/ShelfVision/DataserV4``.
Версия = человекочитаемая метка + короткий хэш состава файлов.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, Optional

from .. import mlflow_utils
from ..config import DataConfig
from .validate import DatasetReport


def dataset_fingerprint(root: str | Path) -> str:
    """Хэш состава датасета: имена, размеры изображений и содержимое лейблов."""
    root = Path(root)
    digest = hashlib.sha256()
    if not root.exists():
        return digest.hexdigest()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        if path.name in {"data.yaml", "dataset_report.json"}:
            continue
        rel = path.relative_to(root).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(str(path.stat().st_size).encode("utf-8"))
        if path.suffix.lower() == ".txt":
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _report_summary(report: Optional[DatasetReport]) -> Dict[str, Any]:
    if report is None:
        return {}
    splits: Dict[str, Dict[str, int]] = {}
    for split in ("train", "val", "test"):
        rows = [row for row in report.boxes_per_image if row.get("split") == split]
        if not rows:
            continue
        splits[split] = {
            "images": len(rows),
            "boxes": int(sum(int(row.get("count", 0)) for row in rows)),
            "empty": int(sum(1 for row in rows if int(row.get("count", 0)) == 0)),
        }
    return {
        "total_images": report.num_images,
        "total_boxes": report.num_boxes,
        "total_empty": report.num_empty_images,
        "duplicates": len(report.duplicates),
        "split_leakage": len(report.split_leakage),
        "errors": report.num_errors,
        "warnings": report.num_warnings,
        "splits": splits,
        "class_names": list(report.class_names),
    }


def dataset_version_info(
    data: Optional[DataConfig] = None,
    report: Optional[DatasetReport] = None,
) -> Dict[str, Any]:
    data = data or DataConfig()
    fingerprint = dataset_fingerprint(data.dataset_dir)
    version = f"{data.dataset_version}-{fingerprint[:8]}"
    summary = _report_summary(report)
    return {
        "name": data.dataset_name,
        "version": version,
        "fingerprint": fingerprint,
        "summary": summary,
        "data_yaml": str(data.data_yaml),
        "root": str(data.dataset_dir),
        "class_names": list(data.class_names),
        "splits": data.splits(),
    }


def _log_dataset_logging(info: Dict[str, Any], report: Optional[DatasetReport]) -> None:
    mlflow = mlflow_utils._require_mlflow()
    mlflow.set_tags(
        {
            "dataset.name": info["name"],
            "dataset.version": info["version"],
            "dataset.fingerprint": info["fingerprint"],
            "dataset.root": info["root"],
            "dataset.class_names": ",".join(info["class_names"]),
        }
    )
    mlflow_utils.log_params(
        {
            "dataset.version": info["version"],
            "dataset.fingerprint": info["fingerprint"],
            "dataset.num_classes": len(info["class_names"]),
            "dataset.splits": info["splits"],
        }
    )
    metrics: Dict[str, float] = {}
    for split, stats in (info["summary"].get("splits") or {}).items():
        for key, value in stats.items():
            if isinstance(value, (int, float)):
                metrics[f"data/{split}_{key}"] = float(value)
    if metrics:
        mlflow_utils.log_metrics(metrics)
    mlflow.log_artifact(info["data_yaml"])
    if report is not None:
        mlflow.log_dict(report.to_dict(), "dataset/dataset_report.json")


def log_dataset_version(
    data: Optional[DataConfig] = None,
    report: Optional[DatasetReport] = None,
    experiment_name: str = "shelfvision-datasets",
    run_name: Optional[str] = None,
    tracking_dir: str | Path = "mlruns",
    tracking_uri: Optional[str] = None,
) -> Dict[str, Any]:
    """Логирует версию датасета отдельным run'ом MLflow."""
    data = data or DataConfig()
    info = dataset_version_info(data, report)
    mlflow = mlflow_utils._require_mlflow()
    mlflow_utils.setup_mlflow(
        tracking_dir=tracking_dir,
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
    )
    with mlflow.start_run(run_name=run_name or f"dataset-{info['version']}") as run:
        _log_dataset_logging(info, report)
        info["run_id"] = run.info.run_id
    return info


def log_dataset_to_active_run(
    data: Optional[DataConfig] = None,
    report: Optional[DatasetReport] = None,
) -> Dict[str, Any]:
    """Добавляет информацию о датасете в текущий тренировочный run."""
    data = data or DataConfig()
    info = dataset_version_info(data, report)
    _log_dataset_logging(info, report)
    return info
