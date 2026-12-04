"""Хелперы YOLO-датасета: data.yaml, поиск сплитов, чтение лейблов."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def write_data_yaml(
    root: str | Path,
    class_names: Sequence[str],
    train: str = "train/images",
    val: str = "valid/images",
    test: Optional[str] = "test/images",
    path_root: Optional[str | Path] = None,
) -> Path:
    """Пишет data.yaml в формате Ultralytics с абсолютным ``path``."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(path_root).resolve() if path_root else root.resolve()
    payload: Dict[str, object] = {
        "path": str(dataset_path),
        "train": train,
        "val": val,
        "names": {i: name for i, name in enumerate(class_names)},
    }
    if test and (root / test).exists():
        payload["test"] = test
    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8"
    )
    return data_yaml


def read_data_yaml(path: str | Path) -> Dict[str, object]:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def read_class_names(path: str | Path) -> List[str]:
    """Возвращает имена классов из data.yaml (names: dict или list)."""
    payload = read_data_yaml(path)
    names = payload.get("names", [])
    if isinstance(names, dict):
        return [str(names[key]) for key in sorted(names, key=lambda value: int(value))]
    return [str(name) for name in names]


def resolve_split_dirs(root: str | Path, split: str) -> Tuple[Optional[Path], Optional[Path]]:
    """Поддерживает раскладки:

    * ``<root>/<split>/images`` + ``<root>/<split>/labels`` (Roboflow, наш split);
    * ``<root>/images/<split>`` + ``<root>/labels/<split>`` (Ultralytics).
    """
    root = Path(root)
    candidates = [
        (root / split / "images", root / split / "labels"),
        (root / "images" / split, root / "labels" / split),
    ]
    for images_dir, labels_dir in candidates:
        if images_dir.is_dir():
            return images_dir, labels_dir
    return None, None


def iter_images(images_dir: str | Path) -> Iterable[Path]:
    images_dir = Path(images_dir)
    if not images_dir.is_dir():
        return []
    return sorted(
        path
        for path in images_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )


def read_yolo_label(
    label_path: str | Path,
) -> List[Tuple[int, float, float, float, float]]:
    """Читает YOLO-лейбл: список (class_id, cx, cy, w, h)."""
    path = Path(label_path)
    boxes: List[Tuple[int, float, float, float, float]] = []
    if not path.exists():
        return boxes
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, width, height = (float(value) for value in parts[1:])
        except ValueError:
            continue
        if width > 0 and height > 0:
            boxes.append((cls, cx, cy, width, height))
    return boxes


def count_label_boxes(label_path: str | Path, class_filter: Optional[int] = None) -> int:
    if class_filter is None:
        return len(read_yolo_label(label_path))
    return sum(1 for box in read_yolo_label(label_path) if box[0] == class_filter)
