"""Утилиты MLflow: SQLite tracking, логирование конфигов, датасетов и метрик.

Импорт mlflow ленивый, чтобы модули данных работали без установленного mlflow.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def is_available() -> bool:
    try:
        import mlflow  # noqa: F401
    except Exception:
        return False
    return True


def _require_mlflow():
    try:
        import mlflow
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise ImportError("mlflow не установлен. Установите: pip install mlflow") from exc
    return mlflow


def _resolve_local(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def resolve_sqlite_uri(db_path: str | Path = "mlflow.db") -> str:
    path = _resolve_local(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{path.resolve().as_posix()}"


def resolve_artifact_location(artifact_dir: str | Path = "mlruns") -> str:
    path = _resolve_local(artifact_dir)
    path.mkdir(parents=True, exist_ok=True)
    return path.resolve().as_uri()


def resolve_tracking_uri(
    tracking_dir: str | Path = "mlruns", db_path: str | Path = "mlflow.db"
) -> str:
    return resolve_sqlite_uri(db_path)


def setup_mlflow(
    tracking_dir: str | Path = "mlruns",
    experiment_name: str = "shelfvision-detector",
    tracking_uri: Optional[str] = None,
    db_path: str | Path = "mlflow.db",
    artifact_dir: Optional[str | Path] = None,
) -> str:
    """Настраивает SQLite tracking URI и эксперимент. Возвращает experiment_id."""
    mlflow = _require_mlflow()
    mlflow.set_tracking_uri(tracking_uri or resolve_sqlite_uri(db_path))

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        location = resolve_artifact_location(artifact_dir or tracking_dir)
        try:
            mlflow.create_experiment(experiment_name, artifact_location=location)
        except Exception:
            pass
    mlflow.set_experiment(experiment_name)
    experiment = mlflow.get_experiment_by_name(experiment_name)
    return experiment.experiment_id if experiment else ""


def get_git_commit() -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip()
    except Exception:
        return None


def file_sha256(path: str | Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dataset_fingerprint(root: str | Path) -> str:
    """Хэш состава датасета: относительные пути + размеры файлов."""
    root = Path(root)
    digest = hashlib.sha256()
    if not root.exists():
        return digest.hexdigest()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        digest.update(rel.encode("utf-8"))
        digest.update(str(path.stat().st_size).encode("utf-8"))
    return digest.hexdigest()


def _sanitize(value: Any) -> Any:
    if isinstance(value, (str, int, float, bool)):
        return value
    if value is None:
        return "None"
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, default=str)
    return str(value)


def log_params(params: Dict[str, Any]) -> None:
    mlflow = _require_mlflow()
    mlflow.log_params({str(key): _sanitize(value) for key, value in params.items()})


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def log_metrics(metrics: Dict[str, Any], step: Optional[int] = None) -> None:
    mlflow = _require_mlflow()
    clean = {str(key): float(value) for key, value in metrics.items() if _is_number(value)}
    if clean:
        mlflow.log_metrics(clean, step=step)


def log_json(data: Any, artifact_file: str) -> None:
    mlflow = _require_mlflow()
    mlflow.log_dict(data, artifact_file)


def log_artifacts(path: str | Path, artifact_path: Optional[str] = None) -> None:
    mlflow = _require_mlflow()
    path = Path(path)
    if path.exists():
        mlflow.log_artifacts(str(path), artifact_path=artifact_path)


def log_dataset_stats(report: Any) -> None:
    mlflow = _require_mlflow()
    metrics: Dict[str, float] = {}
    for attr in ("num_images", "num_labels", "num_boxes", "num_empty_images"):
        value = getattr(report, attr, None)
        if _is_number(value):
            metrics[f"data/{attr}"] = float(value)
    log_metrics(metrics)

    for class_name, count in (getattr(report, "boxes_per_class", {}) or {}).items():
        if _is_number(count):
            safe = str(class_name).replace(" ", "_")
            log_metrics({f"data/boxes_{safe}": float(count)})


def log_report(report: Any, artifact_file: str = "dataset_report.json") -> None:
    mlflow = _require_mlflow()
    payload = report.to_dict() if hasattr(report, "to_dict") else report
    mlflow.log_dict(payload, artifact_file)


@contextmanager
def start_run(
    cfg: Any,
    run_name: Optional[str] = None,
    extra_tags: Optional[Dict[str, str]] = None,
    tracking_dir: str | Path = "mlruns",
    experiment_name: str = "shelfvision-detector",
    tracking_uri: Optional[str] = None,
) -> Iterator[Any]:
    """Контекстный менеджер запуска MLflow с логированием конфига и git-commit."""
    mlflow = _require_mlflow()
    setup_mlflow(
        tracking_dir=tracking_dir,
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
    )

    tags: Dict[str, str] = {}
    git_commit = get_git_commit()
    if git_commit:
        tags["git.commit"] = git_commit
    tags.update({str(k): str(v) for k, v in (getattr(cfg, "tags", {}) or {}).items()})
    if extra_tags:
        tags.update({str(k): str(v) for k, v in extra_tags.items()})

    flat = cfg.to_flat_dict() if hasattr(cfg, "to_flat_dict") else dict(cfg)
    with mlflow.start_run(run_name=run_name or getattr(cfg, "name", None)) as run:
        if tags:
            mlflow.set_tags(tags)
        log_params(flat)
        yield run


def list_experiments(tracking_dir: str | Path = "mlruns") -> List[str]:
    mlflow = _require_mlflow()
    mlflow.set_tracking_uri(resolve_tracking_uri(tracking_dir))
    return [experiment.name for experiment in mlflow.search_experiments()]
