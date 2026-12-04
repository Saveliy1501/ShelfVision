"""Валидация YOLO-датасета и сбор статистики для EDA.

Проверяет: пары image/label, корректность координат и классов, битые файлы,
дубликаты изображений и утечки между сплитами, "сиротские" лейблы.
Не требует Pillow/OpenCV — размеры картинок читаются из заголовков файлов.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from .yolo import IMAGE_EXTS, iter_images, resolve_split_dirs


@dataclass
class DatasetReport:
    root: str
    splits: Dict[str, str]
    class_names: List[str]
    num_images: int = 0
    num_labels: int = 0
    num_boxes: int = 0
    num_empty_images: int = 0
    boxes_per_class: Dict[str, int] = field(default_factory=dict)
    boxes_per_image: List[Dict[str, object]] = field(default_factory=list)
    image_sizes: List[Dict[str, object]] = field(default_factory=list)
    bbox_areas: List[float] = field(default_factory=list)
    duplicates: List[Dict[str, object]] = field(default_factory=list)
    split_leakage: List[Dict[str, object]] = field(default_factory=list)
    issues: List[Dict[str, object]] = field(default_factory=list)
    issues_truncated: bool = False

    @property
    def num_errors(self) -> int:
        return sum(1 for issue in self.issues if issue.get("level") == "error")

    @property
    def num_warnings(self) -> int:
        return sum(1 for issue in self.issues if issue.get("level") == "warning")

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _jpeg_size(path: Path) -> Optional[Tuple[int, int]]:
    sof_markers = {
        0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
        0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
    }
    with open(path, "rb") as handle:
        handle.read(2)
        while True:
            byte = handle.read(1)
            if not byte:
                return None
            while byte != b"\xff":
                byte = handle.read(1)
                if not byte:
                    return None
            marker = handle.read(1)
            while marker == b"\xff":
                marker = handle.read(1)
            if not marker:
                return None
            code = marker[0]
            if code in (0xD8, 0xD9) or 0xD0 <= code <= 0xD7:
                continue
            length_bytes = handle.read(2)
            if len(length_bytes) < 2:
                return None
            length = int.from_bytes(length_bytes, "big")
            if code in sof_markers:
                handle.read(1)
                height = int.from_bytes(handle.read(2), "big")
                width = int.from_bytes(handle.read(2), "big")
                return width, height
            handle.seek(length - 2, 1)


def read_image_size(path: str | Path) -> Optional[Tuple[int, int]]:
    """Возвращает (width, height) без загрузки изображения целиком."""
    path = Path(path)
    try:
        with open(path, "rb") as handle:
            head = handle.read(32)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
        if head[:2] == b"\xff\xd8":
            return _jpeg_size(path)
        if head[:2] == b"BM":
            width = int.from_bytes(head[18:22], "little")
            height = abs(int.from_bytes(head[22:26], "little"))
            return width, height
        if head[:6] in (b"GIF87a", b"GIF89a"):
            return int.from_bytes(head[6:8], "little"), int.from_bytes(head[8:10], "little")
    except Exception:
        pass
    try:  # последний шанс — Pillow, если установлен
        from PIL import Image

        with Image.open(path) as image:
            return image.size
    except Exception:
        return None


def _parse_label(
    path: Path, num_classes: int
) -> Tuple[List[Tuple[int, float, float, float, float]], List[str]]:
    boxes: List[Tuple[int, float, float, float, float]] = []
    errors: List[str] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for line_no, line in enumerate(text.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            errors.append(f"строка {line_no}: ожидается 5 значений, получено {len(parts)}")
            continue
        try:
            cls = int(float(parts[0]))
            cx, cy, bw, bh = (float(value) for value in parts[1:])
        except ValueError:
            errors.append(f"строка {line_no}: нечисловые значения")
            continue
        if not 0 <= cls < num_classes:
            errors.append(f"строка {line_no}: класс {cls} вне диапазона [0, {num_classes - 1}]")
            continue
        if bw <= 0 or bh <= 0:
            errors.append(f"строка {line_no}: неположительный размер бокса")
            continue
        boxes.append((cls, cx, cy, bw, bh))
    return boxes, errors


def validate_yolo_dataset(
    root: str | Path,
    splits: Union[Dict[str, str], Sequence[str]],
    class_names: Sequence[str],
    max_issues: int = 300,
) -> DatasetReport:
    """Полная валидация датасета + статистика.

    splits: либо {"train": "train", ...}, либо ["train", "valid", ...].
    """
    root = Path(root)
    class_names = [str(name) for name in class_names]
    if isinstance(splits, dict):
        split_items = list(splits.items())
    else:
        split_items = [(name, name) for name in splits]

    report = DatasetReport(
        root=str(root),
        splits={name: subdir for name, subdir in split_items},
        class_names=class_names,
        boxes_per_class={name: 0 for name in class_names},
    )
    hashes: Dict[str, List[Tuple[str, str]]] = {}
    issues_truncated = False

    def add_issue(level: str, kind: str, path: Optional[Path], message: str) -> None:
        nonlocal issues_truncated
        if len(report.issues) >= max_issues:
            issues_truncated = True
            return
        report.issues.append(
            {
                "level": level,
                "type": kind,
                "path": str(path.relative_to(root)) if path else "",
                "message": message,
            }
        )

    for split_name, subdir in split_items:
        images_dir, labels_dir = resolve_split_dirs(root, subdir)
        if images_dir is None:
            add_issue("error", "missing_split", root / subdir, "не найден каталог изображений")
            continue
        if labels_dir is None or not labels_dir.is_dir():
            add_issue("error", "missing_labels_dir", root / subdir, "не найден каталог лейблов")

        matched_labels = set()
        for image_path in iter_images(images_dir):
            report.num_images += 1
            rel = image_path.relative_to(root).as_posix()
            size = read_image_size(image_path)
            if size is None:
                add_issue("warning", "unreadable_image", image_path, "не удалось прочитать размер")
            report.image_sizes.append(
                {
                    "path": rel,
                    "split": split_name,
                    "width": size[0] if size else None,
                    "height": size[1] if size else None,
                }
            )
            hashes.setdefault(_sha256(image_path), []).append((split_name, rel))

            label_path = labels_dir / f"{image_path.stem}.txt" if labels_dir else None
            if label_path is None or not label_path.exists():
                add_issue("warning", "missing_label", image_path, "нет файла лейбла (считается фоном)")
                report.num_empty_images += 1
                report.boxes_per_image.append(
                    {"path": rel, "split": split_name, "count": 0}
                )
                continue

            matched_labels.add(label_path.name)
            report.num_labels += 1
            boxes, errors = _parse_label(label_path, len(class_names))
            for error in errors:
                add_issue("error", "bad_label", label_path, error)

            if not boxes:
                report.num_empty_images += 1
            for cls, cx, cy, bw, bh in boxes:
                report.num_boxes += 1
                report.bbox_areas.append(bw * bh)
                report.boxes_per_class[class_names[cls]] += 1
                if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
                    add_issue("warning", "center_out_of_range", label_path, f"центр ({cx:.3f}, {cy:.3f})")
                if bw > 1.0 or bh > 1.0:
                    add_issue("warning", "box_too_large", label_path, f"размер ({bw:.3f}, {bh:.3f})")

            report.boxes_per_image.append(
                {"path": rel, "split": split_name, "count": len(boxes)}
            )

        if labels_dir and labels_dir.is_dir():
            for label_path in sorted(labels_dir.glob("*.txt")):
                if label_path.name not in matched_labels:
                    add_issue("warning", "orphan_label", label_path, "лейбл без изображения")

    for digest, files in hashes.items():
        if len(files) > 1:
            report.duplicates.append(
                {"sha256": digest[:12], "files": [f"{split}:{rel}" for split, rel in files]}
            )
            if len({split for split, _ in files}) > 1:
                report.split_leakage.append(
                    {"sha256": digest[:12], "files": [f"{split}:{rel}" for split, rel in files]}
                )

    report.issues_truncated = issues_truncated
    return report


def save_report(report: DatasetReport, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return path


def print_summary(report: DatasetReport) -> None:
    print(f"Датасет: {report.root}")
    print(f"  изображений: {report.num_images}")
    print(f"  лейбл-файлов: {report.num_labels}")
    print(f"  боксов (фейсингов): {report.num_boxes}")
    print(f"  пустых изображений: {report.num_empty_images}")
    print("  по классам:")
    for name, count in report.boxes_per_class.items():
        print(f"    {name}: {count}")
    print(f"  дубликатов: {len(report.duplicates)}")
    print(f"  утечек между сплитами: {len(report.split_leakage)}")
    print(f"  ошибок: {report.num_errors}, предупреждений: {report.num_warnings}")
    if report.issues_truncated:
        print("  (список проблем обрезан)")
    for issue in report.issues[:10]:
        print(f"    [{issue['level']}] {issue['type']}: {issue['path']} — {issue['message']}")
