"""Визуальный контроль обучения: превью GT + предсказаний в MLflow."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

from .dataset.yolo import read_yolo_label, resolve_split_dirs


def pick_preview_images(
    dataset_dir: str | Path,
    split: str = "valid",
    limit: int = 2,
) -> List[Dict[str, Any]]:
    """Детерминированно выбирает изображения для превью.

    Берём самые плотные по числу GT кадры — на них лучше видно ошибки
    недосчёта/пересчёта. Если кадров меньше ``limit``, вернём сколько есть.
    """
    images_dir, labels_dir = resolve_split_dirs(dataset_dir, split)
    if images_dir is None or labels_dir is None:
        return []

    rows: List[Dict[str, Any]] = []
    for image_path in sorted(images_dir.glob("*")):
        if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        label_path = labels_dir / f"{image_path.stem}.txt"
        count = len(read_yolo_label(label_path))
        rows.append(
            {
                "path": image_path,
                "label_path": label_path,
                "gt": count,
            }
        )
    rows.sort(key=lambda item: (-int(item["gt"]), str(item["path"])))
    return rows[: max(0, int(limit))]


def log_training_previews(
    mlflow: Any,
    predictor: Mapping[str, Any],
    previews: Sequence[Mapping[str, Any]],
    output_dir: str | Path,
    epoch: int,
    label: str = "pred",
    conf: float = 0.25,
    iou: float = 0.6,
    max_det: int = 300,
    artifact_path: Optional[str] = None,
) -> List[Path]:
    """Рисует GT + предсказания и логирует PNG в текущий MLflow run."""
    from .infer import predict, render_comparison

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []

    for item in previews:
        image_path = Path(item["path"])
        label_path = Path(item["label_path"])
        try:
            predictions = predict(
                predictor,
                [image_path],
                conf=conf,
                iou=iou,
                max_det=max_det,
            )
            output_path = output_dir / f"epoch_{int(epoch):03d}_{image_path.stem}.png"
            render_comparison(
                image_path,
                label_path,
                {label: predictions},
                output_path,
            )
            saved.append(output_path)
            if mlflow is not None:
                mlflow.log_artifact(
                    str(output_path),
                    artifact_path=artifact_path or "previews",
                )
        except Exception as exc:  # превью не должны ломать обучение
            print(f"[warn] не удалось построить превью {image_path.name}: {exc}")
    return saved
