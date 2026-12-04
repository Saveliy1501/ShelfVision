"""Инференс YOLO/RT-DETR/HF DETR и визуализация предсказаний."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from .dataset.yolo import read_yolo_label, resolve_split_dirs


def _require_torch():
    import torch

    return torch


def _require_ultralytics():
    from ultralytics import RTDETR, YOLO

    return YOLO, RTDETR


def _boxes_from_result(result: Any, conf: float) -> Dict[str, Any]:
    boxes_obj = getattr(result, "boxes", None)
    if boxes_obj is None or len(boxes_obj) == 0:
        return {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "labels": np.zeros((0,), dtype=np.float32),
            "count": 0,
        }
    boxes = boxes_obj.xyxy.detach().cpu().numpy()
    scores = boxes_obj.conf.detach().cpu().numpy()
    labels = boxes_obj.cls.detach().cpu().numpy()
    mask = scores >= conf
    boxes, scores, labels = boxes[mask], scores[mask], labels[mask]
    return {
        "boxes": boxes,
        "scores": scores,
        "labels": labels,
        "count": int(len(boxes)),
    }


def load_predictor(
    family: str,
    weights: str | Path,
    model_id: Optional[str] = None,
    class_names: Sequence[str] = ("Our_brand",),
    imgsz: int = 640,
    max_size: int = 1333,
    device: str = "cuda",
    lora: bool = False,
    lora_target_modules: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Загружает модель и параметры, нужные для predict()."""
    family = str(family).lower()
    weights = str(weights)
    if family in {"yolo", "rtdetr"}:
        YOLO, RTDETR = _require_ultralytics()
        model_cls = RTDETR if family == "rtdetr" else YOLO
        return {
            "family": family,
            "model": model_cls(weights),
            "imgsz": imgsz,
            "device": device,
        }
    if family in {"hf_detr", "detr"}:
        from .train.hf_detr import _process_image, load_detr_model

        torch = _require_torch()
        if not model_id:
            raise ValueError("Для HF DETR нужен model_id")
        processor, model = load_detr_model(str(model_id), list(class_names))
        if lora:
            from .train.strategies import apply_lora

            model = apply_lora(
                model,
                target_modules=list(
                    lora_target_modules
                    or ["q_proj", "k_proj", "v_proj", "o_proj"]
                ),
                verbose=False,
            )
        state = torch.load(weights, map_location=device)
        model.load_state_dict(state)
        model.to(device)
        model.eval()
        return {
            "family": "hf_detr",
            "model": model,
            "processor": processor,
            "process_image": _process_image,
            "imgsz": imgsz,
            "max_size": max_size,
            "device": device,
        }
    raise ValueError(f"Неизвестное семейство модели: {family}")


def predict(
    predictor: Mapping[str, Any],
    images: Sequence[str | Path],
    conf: float = 0.25,
    iou: float = 0.6,
    max_det: int = 300,
) -> List[Dict[str, Any]]:
    """Возвращает по одному словарю на изображение."""
    family = str(predictor["family"]).lower()
    paths = [Path(image) for image in images]
    if family in {"yolo", "rtdetr"}:
        results = predictor["model"].predict(
            source=[str(path) for path in paths],
            imgsz=int(predictor["imgsz"]),
            device=str(predictor["device"]),
            conf=float(conf),
            iou=float(iou),
            max_det=int(max_det),
            save=False,
            stream=False,
            verbose=False,
        )
        output = []
        for result in results:
            item = _boxes_from_result(result, conf)
            item["path"] = str(getattr(result, "path", ""))
            item["image"] = Path(item["path"]).stem
            output.append(item)
        return output

    torch = _require_torch()
    from PIL import Image

    model = predictor["model"]
    processor = predictor["processor"]
    process_image = predictor["process_image"]
    device = predictor["device"]
    output = []
    with torch.no_grad():
        for path in paths:
            image = Image.open(path).convert("RGB")
            pixel = process_image(
                processor,
                image,
                int(predictor["imgsz"]),
                int(predictor.get("max_size", 1333)),
            )
            kwargs = {"pixel_values": pixel["pixel_values"].to(device)}
            if "pixel_mask" in pixel:
                kwargs["pixel_mask"] = pixel["pixel_mask"].to(device)
            outputs = model(**kwargs)
            processed = processor.post_process_object_detection(
                outputs,
                threshold=float(conf),
                target_sizes=[image.size[::-1]],
            )[0]
            boxes = processed["boxes"].detach().cpu().numpy()
            scores = processed["scores"].detach().cpu().numpy()
            labels = processed["labels"].detach().cpu().numpy()
            if len(boxes) > max_det:
                boxes, scores, labels = boxes[:max_det], scores[:max_det], labels[:max_det]
            output.append(
                {
                    "path": str(path),
                    "image": path.stem,
                    "boxes": boxes,
                    "scores": scores,
                    "labels": labels,
                    "count": int(len(boxes)),
                }
            )
    return output


def gt_boxes_xyxy(label_path: str | Path, width: int, height: int) -> np.ndarray:
    boxes = read_yolo_label(label_path)
    if not boxes:
        return np.zeros((0, 4), dtype=np.float32)
    values = []
    for _, cx, cy, bw, bh in boxes:
        x1 = (cx - bw / 2.0) * width
        y1 = (cy - bh / 2.0) * height
        x2 = (cx + bw / 2.0) * width
        y2 = (cy + bh / 2.0) * height
        values.append([x1, y1, x2, y2])
    return np.asarray(values, dtype=np.float32)


def select_example_images(
    dataset_dir: str | Path = "D:/ShelfVision/DataserV4",
    split: str = "test",
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Выбирает максимум, пустое и медианное изображение по числу GT."""
    images_dir, labels_dir = resolve_split_dirs(dataset_dir, split)
    if images_dir is None or labels_dir is None:
        raise FileNotFoundError(f"Нет сплита {split} в {dataset_dir}")
    rows = []
    for image_path in sorted(images_dir.glob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        label_path = labels_dir / f"{image_path.stem}.txt"
        count = len(read_yolo_label(label_path))
        rows.append({"path": image_path, "label_path": label_path, "gt": count})
    if not rows:
        return []
    rows.sort(key=lambda item: item["gt"])
    selected = [rows[0], rows[len(rows) // 2], rows[-1]]
    unique: List[Dict[str, Any]] = []
    for item in selected:
        if all(item["path"] != other["path"] for other in unique):
            unique.append(item)
    return unique[:limit]


def _draw_boxes(ax: Any, boxes: np.ndarray, color: str, label: str) -> None:
    from matplotlib.patches import Rectangle

    for box in boxes:
        x1, y1, x2, y2 = [float(value) for value in box]
        ax.add_patch(
            Rectangle(
                (x1, y1),
                max(0.0, x2 - x1),
                max(0.0, y2 - y1),
                fill=False,
                edgecolor=color,
                linewidth=1.2,
            )
        )
    ax.set_title(label, fontsize=10)


def render_comparison(
    image_path: str | Path,
    label_path: str | Path,
    predictions: Mapping[str, Sequence[Mapping[str, Any]]],
    output_path: str | Path,
    image_size: Optional[Tuple[int, int]] = None,
) -> Path:
    """Сохраняет GT + предсказания нескольких моделей на одном изображении."""
    import matplotlib.pyplot as plt
    from PIL import Image

    image_path = Path(image_path)
    image = Image.open(image_path).convert("RGB")
    width, height = image_size or image.size
    gt = gt_boxes_xyxy(label_path, width, height)

    panels = [("GT", gt, "#2a9d8f")]
    for name, items in predictions.items():
        if not items:
            panels.append((f"{name}: 0", np.zeros((0, 4)), "#e63946"))
            continue
        first = items[0]
        panels.append(
            (
                f"{name}: {first.get('count', len(first.get('boxes', [])))}",
                np.asarray(first.get("boxes", [])),
                "#e63946",
            )
        )

    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 5.0))
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, boxes, color) in zip(axes, panels):
        ax.imshow(image)
        _draw_boxes(ax, boxes, color, title)
        ax.axis("off")
    fig.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_inference_csv(rows: Iterable[Mapping[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return path
