"""Hard-negative mining для класса Background.

Берём детектор, ищем боксы на train/valid/test детекторного датасета и
сохраняем кропы, которые не совпали с GT, как отрицательный класс.
"""
from __future__ import annotations

import gc
import json
import os
import random
import shutil
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np
from PIL import Image, ImageOps

from .data import IMAGE_EXT, source_id

SPLITS = ("train", "valid", "test")


def _read_boxes(label_path: Path, width: int, height: int) -> np.ndarray:
    if not label_path.exists():
        return np.zeros((0, 4), dtype=np.float32)
    rows: List[List[float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        _, cx, cy, bw, bh = map(float, parts[:5])
        rows.append(
            [
                (cx - bw / 2) * width,
                (cy - bh / 2) * height,
                (cx + bw / 2) * width,
                (cy + bh / 2) * height,
            ]
        )
    return np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 4), dtype=np.float32)


def _iou(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if len(left) == 0 or len(right) == 0:
        return np.zeros((len(left), len(right)), dtype=np.float32)
    lx1, ly1, lx2, ly2 = left[:, None, :].repeat(len(right), axis=1).transpose(2, 0, 1)
    rx1, ry1, rx2, ry2 = right[None, :, :].repeat(len(left), axis=0).transpose(2, 0, 1)
    inter_w = np.maximum(0, np.minimum(lx2, rx2) - np.maximum(lx1, rx1))
    inter_h = np.maximum(0, np.minimum(ly2, ry2) - np.maximum(ly1, ry1))
    inter = inter_w * inter_h
    area_left = np.maximum(0, lx2 - lx1) * np.maximum(0, ly2 - ly1)
    area_right = np.maximum(0, rx2 - rx1) * np.maximum(0, ry2 - ry1)
    union = area_left + area_right - inter
    return np.divide(inter, np.maximum(union, 1e-6))


def _square_crop(image: Image.Image, box: Sequence[float], size: int, margin: float) -> Image.Image:
    width, height = image.size
    x1, y1, x2, y2 = [float(value) for value in box[:4]]
    side = max(x2 - x1, y2 - y1, 1.0) * (1.0 + 2.0 * margin)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    left = max(0, int(round(cx - side / 2.0)))
    top = max(0, int(round(cy - side / 2.0)))
    right = min(width, int(round(cx + side / 2.0)))
    bottom = min(height, int(round(cy + side / 2.0)))
    if right <= left or bottom <= top:
        return Image.new("RGB", (size, size), (0, 0, 0))
    return ImageOps.pad(
        image.crop((left, top, right, bottom)),
        (size, size),
        method=Image.Resampling.BICUBIC,
        color=(0, 0, 0),
    )


def cleanup_near_leakage(target_root: str | Path, max_passes: int = 3) -> List[str]:
    """??????? Background-?????, ???????? ? cross-split near-duplicate ??????."""
    from .data import scan_classifier

    target_root = Path(target_root)
    removed: List[str] = []
    for _ in range(max_passes):
        _, report = scan_classifier(target_root)
        bad: set[str] = set()
        for group in report.near_leakage:
            if not group.get("cross_split"):
                continue
            for path in group.get("paths", []):
                if Path(path).parent.name == "Background":
                    bad.add(str(path))
        if not bad:
            break
        for path in sorted(bad):
            candidate = Path(path)
            if candidate.exists():
                candidate.unlink()
                removed.append(str(candidate))
    return removed


def _link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        return
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def _source_split_map(source_root: Path) -> Tuple[Dict[str, str], List[str]]:
    """source_id -> split по положительным классам; конфликтные source убираем."""
    mapping: Dict[str, str] = {}
    conflicts = set()
    for split in SPLITS:
        split_dir = source_root / split
        if not split_dir.exists():
            continue
        for class_dir in split_dir.iterdir():
            if not class_dir.is_dir() or class_dir.name == "Unlabeled":
                continue
            for path in class_dir.iterdir():
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXT:
                    continue
                sid = source_id(path.name)
                if sid in mapping and mapping[sid] != split:
                    conflicts.add(sid)
                else:
                    mapping[sid] = split
    for sid in conflicts:
        mapping.pop(sid, None)
    return mapping, sorted(conflicts)


def _copy_positive_classes(source_root: Path, target_root: Path) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for split in SPLITS:
        split_dir = source_root / split
        if not split_dir.exists():
            continue
        for class_dir in sorted(path for path in split_dir.iterdir() if path.is_dir()):
            if class_dir.name == "Unlabeled":
                continue
            target_dir = target_root / split / class_dir.name
            count = 0
            for path in class_dir.iterdir():
                if path.is_file() and path.suffix.lower() in IMAGE_EXT:
                    _link_or_copy(path, target_dir / path.name)
                    count += 1
            counts[f"{split}/{class_dir.name}"] = count
    return counts


def build_hard_negative_dataset(
    detector_weights: str | Path,
    detector_root: str | Path,
    source_root: str | Path,
    target_root: str | Path,
    max_per_split: Dict[str, int] | None = None,
    conf: float = 0.12,
    iou: float = 0.7,
    imgsz: int = 960,
    match_iou: float = 0.30,
    max_per_image: int = 20,
    crop_size: int = 512,
    margin: float = 0.10,
    device: str = "0",
    seed: int = 42,
    overwrite: bool = False,
    cleanup_near: bool = True,
) -> Dict[str, Any]:
    """Создаёт датасет с теми же классами + Background.

    Положительные классы линкуются/копируются из source_root, а Background
    нарезается из боксов детектора, не совпавших с GT.
    """
    from ultralytics import YOLO

    detector_root = Path(detector_root)
    source_root = Path(source_root)
    target_root = Path(target_root)
    max_per_split = max_per_split or {"train": 800, "valid": 150, "test": 150}
    if target_root.exists():
        if not overwrite:
            raise FileExistsError(target_root)
        shutil.rmtree(target_root)
    target_root.mkdir(parents=True, exist_ok=True)

    positives = _copy_positive_classes(source_root, target_root)
    source_to_split, conflicts = _source_split_map(source_root)
    model = YOLO(str(detector_weights))
    random.seed(seed)
    report: Dict[str, Any] = {
        "target_root": str(target_root),
        "detector_weights": str(detector_weights),
        "detector_root": str(detector_root),
        "source_root": str(source_root),
        "conf": conf,
        "match_iou": match_iou,
        "positives": positives,
        "ambiguous_sources": len(conflicts),
        "background": {split: 0 for split in SPLITS},
    }
    saved_by_split = {split: 0 for split in SPLITS}

    for split in SPLITS:
        images_dir = detector_root / split / "images"
        labels_dir = detector_root / split / "labels"
        if not images_dir.exists():
            continue
        images = sorted(p for p in images_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)
        random.shuffle(images)
        for image_path in images:
            sid = source_id(image_path.name)
            if sid in conflicts:
                continue
            target_split = source_to_split.get(sid, split)
            limit = int(max_per_split.get(target_split, 0))
            if saved_by_split[target_split] >= limit:
                continue
            try:
                with Image.open(image_path) as source:
                    image = source.convert("RGB")
            except Exception:
                continue
            width, height = image.size
            gt = _read_boxes(labels_dir / f"{image_path.stem}.txt", width, height)
            prediction = model.predict(
                source=str(image_path),
                conf=conf,
                iou=iou,
                imgsz=imgsz,
                device=device,
                verbose=False,
                stream=False,
            )
            boxes = prediction[0].boxes if prediction else None
            if boxes is None or len(boxes) == 0:
                continue
            xyxy = boxes.xyxy.detach().cpu().numpy()
            overlaps = _iou(xyxy, gt)
            max_overlap = overlaps.max(axis=1) if overlaps.size else np.zeros(len(xyxy))
            for index, (box, overlap) in enumerate(zip(xyxy, max_overlap)):
                if saved_by_split[target_split] >= limit or index >= max_per_image:
                    break
                if float(overlap) >= match_iou:
                    continue
                crop = _square_crop(image, box, crop_size, margin)
                out = target_root / target_split / "Background" / f"{image_path.stem}_{index:02d}.jpg"
                out.parent.mkdir(parents=True, exist_ok=True)
                crop.save(out, quality=95)
                saved_by_split[target_split] += 1
            if saved_by_split[target_split] >= limit:
                continue
        print(split, "done, background total:", saved_by_split, flush=True)

    report["background"] = dict(saved_by_split)
    if cleanup_near:
        report["near_cleanup_removed"] = cleanup_near_leakage(target_root)
    (target_root / "background_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    del model
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass
    return report
