"""Данные классификатора: split/класс/изображения + аудит и версия в MLflow.

Формат датасета::

    DatasetClassificationV1/
    ├── train/<class_name>/*.jpg
    ├── valid/<class_name>/*.jpg
    └── test/<class_name>/*.jpg

Классы ``Unlabeled`` и любые другие из ``excluded_classes`` не попадают
в обучение, но остаются в отчёте.
"""
from __future__ import annotations

import csv
import hashlib
import re
import statistics
import tempfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from PIL import Image

from .. import mlflow_utils
from ..config import ClassifierDataConfig

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class ClassificationRecord:
    path: Path
    label: int
    class_name: str
    split: str
    sha256: str = ""
    width: int = 0
    height: int = 0


@dataclass
class ClassificationDatasetReport:
    root: str
    class_names: List[str]
    counts: Dict[str, Dict[str, int]]
    excluded_counts: Dict[str, Dict[str, int]]
    excluded_classes: List[str]
    duplicates: List[Dict[str, object]] = field(default_factory=list)
    split_leakage: List[Dict[str, object]] = field(default_factory=list)
    invalid_images: List[Dict[str, str]] = field(default_factory=list)
    image_sizes: Dict[str, int] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    @property
    def num_records(self) -> int:
        return sum(sum(rows.values()) for rows in self.counts.values())

    @property
    def num_errors(self) -> int:
        return len(self.errors) + len(self.invalid_images)

    @property
    def num_warnings(self) -> int:
        return len(self.warnings)

    def total(self, split: str) -> int:
        return int(sum((self.counts.get(split) or {}).values()))

    def to_dict(self) -> Dict[str, object]:
        return {
            "root": self.root,
            "class_names": list(self.class_names),
            "counts": self.counts,
            "excluded_counts": self.excluded_counts,
            "excluded_classes": list(self.excluded_classes),
            "duplicates": self.duplicates,
            "split_leakage": self.split_leakage,
            "invalid_images": self.invalid_images,
            "image_sizes": self.image_sizes,
            "warnings": self.warnings,
            "errors": self.errors,
            "num_classes": self.num_classes,
            "num_records": self.num_records,
            "num_errors": self.num_errors,
            "num_warnings": self.num_warnings,
        }


def _file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_key(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9_./-]+", "_", str(value).strip())
    return value.strip("_") or "metric"


def scan_classification_dataset(
    data: Optional[ClassifierDataConfig] = None,
    hash_images: bool = True,
) -> Tuple[List[ClassificationRecord], ClassificationDatasetReport]:
    """Сканирует папку, проверяет изображения, дубликаты и утечки между split."""
    data = data or ClassifierDataConfig()
    root = data.dataset_dir
    if not root.exists():
        raise FileNotFoundError(
            f"Папка классификатора не найдена: {root}. "
            "Проверьте ClassifierDataConfig.root."
        )

    splits = data.splits()
    train_dir = root / splits["train"]
    if not train_dir.exists():
        raise FileNotFoundError(f"Нет train-папки: {train_dir}")

    excluded = set(data.excluded_classes)
    train_classes = sorted(
        path.name
        for path in train_dir.iterdir()
        if path.is_dir() and path.name not in excluded
    )
    if not train_classes:
        raise ValueError(f"В train не найдено ни одного класса: {train_dir}")

    label_map = {name: index for index, name in enumerate(train_classes)}
    records: List[ClassificationRecord] = []
    report = ClassificationDatasetReport(
        root=str(root),
        class_names=train_classes,
        counts={},
        excluded_counts={},
        excluded_classes=sorted(excluded),
    )

    for split, split_name in splits.items():
        split_dir = root / split_name
        report.counts[split] = {name: 0 for name in train_classes}
        report.excluded_counts[split] = {}
        if not split_dir.exists():
            report.warnings.append(f"Нет split-папки: {split_dir}")
            continue

        for class_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            class_name = class_dir.name
            files = sorted(
                path
                for path in class_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            )
            if class_name in excluded:
                report.excluded_counts[split][class_name] = len(files)
                continue
            if class_name not in label_map:
                report.warnings.append(
                    f"{split}: класс '{class_name}' отсутствует в train, пропущен"
                )
                continue

            for path in files:
                try:
                    with Image.open(path) as image:
                        image.verify()
                    with Image.open(path) as image:
                        width, height = image.size
                except Exception as exc:
                    report.invalid_images.append(
                        {"path": str(path), "error": str(exc)}
                    )
                    continue

                digest = _file_sha256(path) if hash_images else ""
                records.append(
                    ClassificationRecord(
                        path=path,
                        label=label_map[class_name],
                        class_name=class_name,
                        split=split,
                        sha256=digest,
                        width=width,
                        height=height,
                    )
                )
                report.counts[split][class_name] += 1
                report.image_sizes[f"{width}x{height}"] = (
                    report.image_sizes.get(f"{width}x{height}", 0) + 1
                )

    if hash_images:
        by_hash: Dict[str, List[ClassificationRecord]] = defaultdict(list)
        for record in records:
            if record.sha256:
                by_hash[record.sha256].append(record)
        for digest, group in by_hash.items():
            if len(group) < 2:
                continue
            paths = [str(record.path.relative_to(root)) for record in group]
            splits_in_group = sorted({record.split for record in group})
            duplicate = {
                "sha256": digest,
                "paths": paths,
                "splits": splits_in_group,
            }
            report.duplicates.append(duplicate)
            if len(splits_in_group) > 1:
                report.split_leakage.append(duplicate)

    if report.num_records == 0:
        raise ValueError("Не найдено ни одного изображения для обучения.")
    return records, report


def class_counts(
    records: Sequence[ClassificationRecord],
    split: Optional[str] = None,
) -> Dict[str, int]:
    counts: Dict[str, int] = Counter(
        record.class_name for record in records if split is None or record.split == split
    )
    return dict(counts)


def minority_class_names(
    records: Sequence[ClassificationRecord],
    quantile: float = 0.5,
) -> List[str]:
    """Классы с числом примеров не выше квантиля (по умолчанию медианы)."""
    counts = class_counts(records, split="train")
    if not counts:
        return []
    values = sorted(counts.values())
    quantile = min(max(float(quantile), 0.0), 1.0)
    if len(values) == 1:
        threshold = values[0]
    else:
        position = quantile * (len(values) - 1)
        lower = int(position)
        upper = min(lower + 1, len(values) - 1)
        threshold = values[lower] + (values[upper] - values[lower]) * (
            position - lower
        )
    return sorted(name for name, count in counts.items() if count <= threshold)


def class_weights(
    counts: Dict[str, int],
    weighting: str = "sqrt_inverse",
    beta: float = 0.999,
) -> Dict[str, float]:
    """Веса классов, нормированные так, чтобы средний вес был 1."""
    positive = {name: max(int(count), 1) for name, count in counts.items()}
    if not positive:
        return {}
    if weighting == "inverse":
        raw = {name: 1.0 / count for name, count in positive.items()}
    elif weighting == "effective":
        beta = min(max(float(beta), 0.0), 0.999999)
        raw = {
            name: (1.0 - beta) / max(1.0 - beta**count, 1e-12)
            for name, count in positive.items()
        }
    elif weighting == "sqrt_inverse":
        raw = {name: 1.0 / (count**0.5) for name, count in positive.items()}
    elif weighting == "none":
        raw = {name: 1.0 for name in positive}
    else:
        raise ValueError(
            f"Неизвестное взвешивание '{weighting}'. "
            "Доступно: inverse, effective, sqrt_inverse, none"
        )
    mean = statistics.fmean(raw.values())
    return {name: value / mean for name, value in raw.items()}


def classification_fingerprint(
    records: Sequence[ClassificationRecord],
    root: str | Path,
) -> str:
    """Хэш состава: split, класс, путь, размер файла и/или SHA-256."""
    digest = hashlib.sha256()
    root = Path(root)
    for record in sorted(records, key=lambda item: str(item.path)):
        rel = record.path.relative_to(root).as_posix()
        digest.update(record.split.encode("utf-8"))
        digest.update(record.class_name.encode("utf-8"))
        digest.update(rel.encode("utf-8"))
        digest.update(str(record.path.stat().st_size).encode("utf-8"))
        if record.sha256:
            digest.update(record.sha256.encode("utf-8"))
    return digest.hexdigest()


def save_manifest(
    records: Sequence[ClassificationRecord],
    path: str | Path,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "split",
                "class_name",
                "label",
                "path",
                "sha256",
                "width",
                "height",
            ],
        )
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    "split": record.split,
                    "class_name": record.class_name,
                    "label": record.label,
                    "path": str(record.path),
                    "sha256": record.sha256,
                    "width": record.width,
                    "height": record.height,
                }
            )
    return path


def classification_version_info(
    data: Optional[ClassifierDataConfig] = None,
    records: Optional[Sequence[ClassificationRecord]] = None,
    report: Optional[ClassificationDatasetReport] = None,
) -> Dict[str, object]:
    data = data or ClassifierDataConfig()
    if records is None:
        records, report = scan_classification_dataset(data)
    fingerprint = classification_fingerprint(records, data.dataset_dir)
    return {
        "name": data.dataset_name,
        "version": f"{data.dataset_version}-{fingerprint[:8]}",
        "fingerprint": fingerprint,
        "root": str(data.dataset_dir),
        "class_names": list(report.class_names) if report else [],
        "counts": report.counts if report else {},
        "num_records": report.num_records if report else len(records),
    }


def log_classification_dataset_to_active_run(
    data: Optional[ClassifierDataConfig] = None,
    records: Optional[Sequence[ClassificationRecord]] = None,
    report: Optional[ClassificationDatasetReport] = None,
    log_manifest: bool = True,
) -> Dict[str, object]:
    """Логирует версию, состав и отчёт классификационного датасета в MLflow."""
    mlflow = mlflow_utils._require_mlflow()
    data = data or ClassifierDataConfig()
    if records is None or report is None:
        records, report = scan_classification_dataset(data)
    info = classification_version_info(data, records, report)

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
            "dataset.splits": data.splits(),
        }
    )

    metrics: Dict[str, float] = {}
    for split, rows in report.counts.items():
        metrics[f"data/{split}_total"] = float(sum(rows.values()))
        for class_name, count in rows.items():
            metrics[f"data/{split}_{_safe_key(class_name)}"] = float(count)
    if metrics:
        mlflow_utils.log_metrics(metrics)

    mlflow.log_dict({"class_names": report.class_names}, "dataset/class_names.json")
    mlflow.log_dict(report.counts, "dataset/class_counts.json")
    mlflow.log_dict(report.to_dict(), "dataset/dataset_report.json")
    if log_manifest:
        with tempfile.TemporaryDirectory() as tmp:
            manifest = save_manifest(records, Path(tmp) / "manifest.csv")
            mlflow.log_artifact(str(manifest), artifact_path="dataset")
    return info


def log_classification_dataset_version(
    data: Optional[ClassifierDataConfig] = None,
    records: Optional[Sequence[ClassificationRecord]] = None,
    report: Optional[ClassificationDatasetReport] = None,
    experiment_name: str = "shelfvision-classifier-datasets",
    run_name: Optional[str] = None,
    tracking_dir: str | Path = "mlruns",
    tracking_uri: Optional[str] = None,
) -> Dict[str, object]:
    """Логирует версию классификационного датасета отдельным MLflow run."""
    data = data or ClassifierDataConfig()
    if records is None or report is None:
        records, report = scan_classification_dataset(data)
    info = classification_version_info(data, records, report)
    mlflow = mlflow_utils._require_mlflow()
    mlflow_utils.setup_mlflow(
        tracking_dir=tracking_dir,
        experiment_name=experiment_name,
        tracking_uri=tracking_uri,
    )
    with mlflow.start_run(run_name=run_name or f"dataset-{info['version']}") as run:
        log_classification_dataset_to_active_run(data, records, report)
        info["run_id"] = run.info.run_id
    return info
