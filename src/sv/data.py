"""Данные, leakage, group-split и подсчёт фейсингов."""
from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SOURCE_RE = re.compile(r"^(.*?)_(?:jpg|jpeg|png|bmp|webp)\.rf\.", re.IGNORECASE)


def source_id(name: str | Path) -> str:
    value = Path(name).name
    match = SOURCE_RE.match(value)
    return match.group(1) if match else Path(value).stem


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dhash(path: Path, size: int = 8) -> str:
    with Image.open(path) as image:
        gray = image.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
        pixels = np.asarray(gray, dtype=np.int16)
    bits = (pixels[:, 1:] > pixels[:, :-1]).flatten()
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def hamming(left: str, right: str) -> int:
    return (int(left, 16) ^ int(right, 16)).bit_count()


def source_leakage(items: Iterable[Tuple[str, str, str]]) -> List[Dict[str, Any]]:
    groups: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for source, split, path in items:
        groups[source].append((split, path))
    result = []
    for source, rows in sorted(groups.items()):
        splits = sorted({split for split, _ in rows})
        if len(splits) > 1:
            result.append(
                {"source_id": source, "splits": splits, "paths": [p for _, p in rows]}
            )
    return result


def near_leakage(items: Iterable[Tuple[str, str, str]], max_distance: int = 5) -> List[Dict[str, Any]]:
    rows = list(items)
    parent = list(range(len(rows)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        a, b = find(left), find(right)
        if a != b:
            parent[b] = a

    for left in range(len(rows)):
        for right in range(left + 1, len(rows)):
            if hamming(rows[left][0], rows[right][0]) <= max_distance:
                union(left, right)

    groups: Dict[int, List[Tuple[str, str]]] = defaultdict(list)
    for index, row in enumerate(rows):
        groups[find(index)].append((row[1], row[2]))
    result = []
    for group in groups.values():
        if len(group) > 1:
            splits = sorted({split for split, _ in group})
            result.append(
                {
                    "splits": splits,
                    "paths": [p for _, p in group],
                    "cross_split": len(splits) > 1,
                }
            )
    return result


@dataclass(frozen=True)
class ClassificationRecord:
    path: Path
    label: int
    class_name: str
    split: str
    sha256: str
    source_id: str
    phash: str


@dataclass
class ClassificationReport:
    root: str
    class_names: List[str]
    counts: Dict[str, Dict[str, int]]
    excluded: List[str]
    excluded_counts: Dict[str, Dict[str, int]]
    duplicates: List[Dict[str, Any]] = field(default_factory=list)
    source_leakage: List[Dict[str, Any]] = field(default_factory=list)
    near_leakage: List[Dict[str, Any]] = field(default_factory=list)
    invalid: List[Dict[str, str]] = field(default_factory=list)

    @property
    def num_records(self) -> int:
        return sum(sum(row.values()) for row in self.counts.values())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DetectorReport:
    root: str
    class_names: List[str]
    counts: Dict[str, Dict[str, int]]
    duplicates: List[Dict[str, Any]] = field(default_factory=list)
    source_leakage: List[Dict[str, Any]] = field(default_factory=list)
    near_leakage: List[Dict[str, Any]] = field(default_factory=list)
    invalid: List[Dict[str, str]] = field(default_factory=list)

    @property
    def num_images(self) -> int:
        return sum(row["images"] for row in self.counts.values())

    @property
    def num_boxes(self) -> int:
        return sum(row["boxes"] for row in self.counts.values())

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def write_data_yaml(root: str | Path, class_names: Sequence[str]) -> Path:
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": str(root.resolve()),
        "train": "train/images",
        "val": "valid/images",
        "test": "test/images",
        "names": {index: name for index, name in enumerate(class_names)},
    }
    path = root / "data.yaml"
    import yaml

    path.write_text(yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def scan_classifier(
    root: str | Path,
    excluded: Sequence[str] = ("Unlabeled",),
    compute_phashes: bool = True,
) -> Tuple[List[ClassificationRecord], ClassificationReport]:
    root = Path(root)
    splits = ("train", "valid", "test")
    excluded_set = set(excluded)
    train_dir = root / "train"
    classes = sorted(
        path.name for path in train_dir.iterdir() if path.is_dir() and path.name not in excluded_set
    )
    if not classes:
        raise ValueError(f"В {train_dir} нет классов")
    label_map = {name: index for index, name in enumerate(classes)}
    records: List[ClassificationRecord] = []
    report = ClassificationReport(
        root=str(root),
        class_names=classes,
        counts={split: {name: 0 for name in classes} for split in splits},
        excluded=list(excluded_set),
        excluded_counts={split: {} for split in splits},
    )
    for split in splits:
        split_dir = root / split
        if not split_dir.exists():
            continue
        for class_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            class_name = class_dir.name
            files = [p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXT]
            if class_name in excluded_set:
                report.excluded_counts[split][class_name] = len(files)
                continue
            if class_name not in label_map:
                continue
            for path in files:
                try:
                    with Image.open(path) as image:
                        image.verify()
                    with Image.open(path) as image:
                        image.size
                except Exception as exc:
                    report.invalid.append({"path": str(path), "error": str(exc)})
                    continue
                records.append(
                    ClassificationRecord(
                        path=path,
                        label=label_map[class_name],
                        class_name=class_name,
                        split=split,
                        sha256=sha256(path),
                        source_id=source_id(path.name),
                        phash=dhash(path) if compute_phashes else "",
                    )
                )
                report.counts[split][class_name] += 1
    _fill_leakage(records, report)
    return records, report


def _fill_leakage(records: Sequence[ClassificationRecord], report: ClassificationReport) -> None:
    by_hash: Dict[str, List[ClassificationRecord]] = defaultdict(list)
    for record in records:
        by_hash[record.sha256].append(record)
    for digest, group in by_hash.items():
        if len(group) > 1:
            item = {
                "sha256": digest,
                "paths": [str(record.path) for record in group],
                "splits": sorted({record.split for record in group}),
            }
            report.duplicates.append(item)
    report.source_leakage = source_leakage(
        (record.source_id, record.split, str(record.path)) for record in records
    )
    if any(record.phash for record in records):
        near = near_leakage(
            (record.phash, record.split, str(record.path))
            for record in records
            if record.phash
        )
        report.near_leakage = [group for group in near if group.get("cross_split")]


def validate_detector(
    root: str | Path,
    class_names: Sequence[str] = ("Our_brand",),
    compute_phashes: bool = True,
) -> DetectorReport:
    root = Path(root)
    report = DetectorReport(
        root=str(root),
        class_names=list(class_names),
        counts={split: {"images": 0, "boxes": 0, "empty": 0} for split in ("train", "valid", "test")},
    )
    source_rows: List[Tuple[str, str, str]] = []
    phash_rows: List[Tuple[str, str, str]] = []
    hashes: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for split in ("train", "valid", "test"):
        images_dir = root / split / "images"
        labels_dir = root / split / "labels"
        if not images_dir.exists():
            continue
        for image_path in sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXT):
            label_path = labels_dir / f"{image_path.stem}.txt"
            try:
                with Image.open(image_path) as image:
                    image.verify()
            except Exception as exc:
                report.invalid.append({"path": str(image_path), "error": str(exc)})
                continue
            boxes = 0
            if label_path.exists():
                boxes = len([line for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()])
            report.counts[split]["images"] += 1
            report.counts[split]["boxes"] += boxes
            report.counts[split]["empty"] += int(boxes == 0)
            rel = str(image_path.relative_to(root))
            digest = sha256(image_path)
            hashes[digest].append((split, rel))
            source_rows.append((source_id(image_path.name), split, rel))
            if compute_phashes:
                phash_rows.append((dhash(image_path), split, rel))
    for digest, group in hashes.items():
        if len(group) > 1:
            report.duplicates.append(
                {
                    "sha256": digest,
                    "paths": [path for _, path in group],
                    "splits": sorted({split for split, _ in group}),
                }
            )
    report.source_leakage = source_leakage(source_rows)
    if compute_phashes:
        near = near_leakage(phash_rows)
        report.near_leakage = [group for group in near if group.get("cross_split")]
    return report


def gt_counts(labels_dir: Path) -> Dict[str, int]:
    result = {}
    for path in labels_dir.glob("*.txt"):
        result[path.stem] = len(
            [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        )
    return result


def counting_metrics(gt: Dict[str, int], pred: Dict[str, int]) -> Dict[str, float]:
    keys = sorted(set(gt) | set(pred))
    true = np.asarray([gt.get(key, 0) for key in keys], dtype=float)
    values = np.asarray([pred.get(key, 0) for key in keys], dtype=float)
    diff = values - true
    return {
        "mae": float(np.mean(np.abs(diff))) if len(diff) else 0.0,
        "rmse": float(np.sqrt(np.mean(diff**2))) if len(diff) else 0.0,
        "exact_match": float(np.mean(diff == 0)) if len(diff) else 0.0,
        "bias": float(np.mean(diff)) if len(diff) else 0.0,
        "num_images": float(len(keys)),
        "total_gt": float(true.sum()),
        "total_pred": float(values.sum()),
    }


def group_split(
    kind: str,
    source: str | Path,
    target: str | Path,
    class_names: Sequence[str] = ("Our_brand",),
    seed: int = 42,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Group-split по source_id + pHash-соседям. kind: yolo|classification."""
    source, target = Path(source), Path(target)
    if target.exists():
        if not overwrite:
            raise FileExistsError(target)
        shutil.rmtree(target)
    groups: Dict[str, List[Any]] = defaultdict(list)
    if kind == "yolo":
        for split in ("train", "valid", "test"):
            images_dir = source / split / "images"
            labels_dir = source / split / "labels"
            if not images_dir.exists():
                continue
            for image_path in sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXT):
                label = labels_dir / f"{image_path.stem}.txt"
                groups[source_id(image_path.name)].append((image_path, label if label.exists() else None))
        path_get = lambda row: row[0]
    else:
        for split in ("train", "valid", "test"):
            split_dir = source / split
            if not split_dir.exists():
                continue
            for class_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
                for path in class_dir.iterdir():
                    if path.is_file() and path.suffix.lower() in IMAGE_EXT:
                        groups[source_id(path.name)].append((class_dir.name, path))
        path_get = lambda row: row[1]

    keys = sorted(groups)
    phashes = {key: [dhash(path_get(row)) for row in groups[key]] for key in keys}
    parent = {key: key for key in keys}

    def find(key: str) -> str:
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for index, left in enumerate(keys):
        for right in keys[index + 1 :]:
            if any(hamming(a, b) <= 5 for a in phashes[left] for b in phashes[right]):
                union(left, right)
    clusters: Dict[str, List[Any]] = defaultdict(list)
    for key in keys:
        clusters[find(key)].extend(groups[key])
    cluster_keys = sorted(clusters)
    random.Random(seed).shuffle(cluster_keys)
    n_train = max(1, int(round(len(cluster_keys) * 0.7)))
    n_val = max(1, int(round(len(cluster_keys) * 0.15))) if len(cluster_keys) >= 3 else 0
    assigned = {"train": [], "valid": [], "test": []}
    for index, key in enumerate(cluster_keys):
        split = "train" if index < n_train else ("valid" if index < n_train + n_val else "test")
        assigned[split].extend(clusters[key])

    if kind == "yolo":
        for split, rows in assigned.items():
            (target / split / "images").mkdir(parents=True, exist_ok=True)
            (target / split / "labels").mkdir(parents=True, exist_ok=True)
            for image_path, label_path in rows:
                shutil.copy2(image_path, target / split / "images" / image_path.name)
                if label_path:
                    shutil.copy2(label_path, target / split / "labels" / label_path.name)
        write_data_yaml(target, class_names)
    else:
        for split, rows in assigned.items():
            for class_name, path in rows:
                out = target / split / class_name
                out.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, out / path.name)
    result = {"sources": len(keys), "clusters": len(cluster_keys), "splits": {k: len(v) for k, v in assigned.items()}}
    (target / "group_split_report.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
