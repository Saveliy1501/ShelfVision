"""Минимальная обёртка MLflow."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _mlflow():
    import mlflow

    return mlflow


def setup(experiment_name: str, tracking_dir: str | Path = "mlruns") -> None:
    mlflow = _mlflow()
    db = PROJECT_ROOT / "mlflow.db"
    artifact_dir = Path(tracking_dir)
    if not artifact_dir.is_absolute():
        artifact_dir = PROJECT_ROOT / artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{db.as_posix()}")
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(experiment_name, artifact_location=artifact_dir.as_uri())
    mlflow.set_experiment(experiment_name)


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except Exception:
        return ""


def params(data: Dict[str, Any]) -> None:
    mlflow = _mlflow()
    flat: Dict[str, str] = {}
    for key, value in data.items():
        if isinstance(value, (str, int, float, bool)):
            flat[str(key)] = str(value)
        else:
            flat[str(key)] = json.dumps(value, ensure_ascii=False, default=str)
    mlflow.log_params(flat)


def metrics(data: Dict[str, Any], step: Optional[int] = None) -> None:
    mlflow = _mlflow()
    clean = {
        str(key): float(value)
        for key, value in data.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    if clean:
        mlflow.log_metrics(clean, step=step)


def artifact(path: str | Path, artifact_path: Optional[str] = None) -> None:
    mlflow = _mlflow()
    path = Path(path)
    if path.exists():
        mlflow.log_artifact(str(path), artifact_path=artifact_path)


def dictionary(data: Any, filename: str) -> None:
    mlflow = _mlflow()
    mlflow.log_dict(data, filename)


def dataset_tags(name: str, version: str, root: str, class_names: list[str]) -> None:
    mlflow = _mlflow()
    mlflow.set_tags(
        {
            "dataset.name": name,
            "dataset.version": version,
            "dataset.root": root,
            "dataset.class_names": ",".join(class_names),
        }
    )
