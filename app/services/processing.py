"""Создание батчей и обработка изображений."""
from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, List, Optional, Sequence, Tuple

from sqlalchemy.orm import Session

from ..config import (
    BRAND_CONFIDENCE,
    BRAND_MARGIN,
    CLASSIFIER_BATCH_SIZE,
    CLASSIFIER_WEIGHTS,
    CROP_SIZE,
    DETECTOR_CONF,
    DETECTOR_CONTAINMENT,
    DETECTOR_DEDUPE_IOU,
    DETECTOR_IOU,
    DETECTOR_IMGSZ,
    DETECTOR_WEIGHTS,
    MAX_DETECTIONS,
)
from ..db import SessionLocal
from ..models import Batch, Detection, Folder, Image
from src.sv.inference import ShelfVisionPipeline


@lru_cache(maxsize=1)
def get_pipeline() -> ShelfVisionPipeline:
    if not DETECTOR_WEIGHTS.exists():
        raise FileNotFoundError(f"Нет весов детектора: {DETECTOR_WEIGHTS}")
    if not CLASSIFIER_WEIGHTS.exists():
        raise FileNotFoundError(f"Нет весов классификатора: {CLASSIFIER_WEIGHTS}")
    return ShelfVisionPipeline(
        detector_weights=DETECTOR_WEIGHTS,
        classifier_weights=CLASSIFIER_WEIGHTS,
        confidence=DETECTOR_CONF,
        iou=DETECTOR_IOU,
        max_det=MAX_DETECTIONS,
        imgsz=DETECTOR_IMGSZ,
        crop_size=CROP_SIZE,
        classifier_batch_size=CLASSIFIER_BATCH_SIZE,
        brand_confidence=BRAND_CONFIDENCE,
        brand_margin=BRAND_MARGIN,
        dedupe_iou=DETECTOR_DEDUPE_IOU,
        containment_threshold=DETECTOR_CONTAINMENT,
    )


def _folder_cache_key(relative_path: str) -> str:
    key = PurePosixPath(relative_path).as_posix().strip("/")
    return "" if key in ("", ".") else key


def create_batch(
    db: Session,
    user_id: int,
    source_type: str,
    source_path: str,
    files: Sequence[Tuple[str, Path]],
    name: str = "batch",
    meta: Optional[dict[str, Any]] = None,
) -> Batch:
    batch = Batch(
        name=name,
        source_type=source_type,
        source_path=source_path,
        status="uploaded",
        created_by=user_id,
        meta=meta or {},
    )
    db.add(batch)
    db.commit()
    db.refresh(batch)

    folder_cache: dict[str, Folder] = {}

    def ensure_folder(relative_dir: str) -> Optional[Folder]:
        key = _folder_cache_key(relative_dir)
        if not key:
            return None
        if key in folder_cache:
            return folder_cache[key]
        parent_path = str(PurePosixPath(key).parent)
        parent = None if parent_path in ("", ".") else ensure_folder(parent_path)
        folder = Folder(
            batch_id=batch.id,
            parent_id=parent.id if parent else None,
            name=PurePosixPath(key).name,
            relative_path=key,
            depth=0 if parent is None else parent.depth + 1,
        )
        db.add(folder)
        db.flush()
        folder_cache[key] = folder
        return folder

    for relative, _ in files:
        rel = _folder_cache_key(relative)
        folder = ensure_folder(str(PurePosixPath(rel).parent))
        db.add(
            Image(
                batch_id=batch.id,
                folder_id=folder.id if folder else None,
                relative_path=rel,
                filename=PurePosixPath(rel).name,
                status="uploaded",
            )
        )
    db.commit()
    return batch


def _process_image(db: Session, pipeline: ShelfVisionPipeline, batch: Batch, image: Image) -> None:
    source = Path(batch.source_path or "") / image.relative_path
    try:
        result = pipeline.predict_image(source)
        image.width, image.height = result["image_size"]
        image.status = "done"
        for detection in result["detections"]:
            x1, y1, x2, y2 = detection["box"]
            db.add(
                Detection(
                    image_id=image.id,
                    x1=float(x1),
                    y1=float(y1),
                    x2=float(x2),
                    y2=float(y2),
                    detector_confidence=float(detection["detector_confidence"]),
                    brand=str(detection["brand"]),
                    brand_confidence=float(detection["confidence"]),
                    topk=detection.get("topk"),
                )
            )
    except Exception as exc:
        image.status = "error"
        image.error = str(exc)
    db.commit()


def process_batch(batch_id: int) -> None:
    """Фоновая обработка батча. Создаёт собственный DB-session."""
    with SessionLocal() as db:
        batch = db.get(Batch, batch_id)
        if batch is None:
            return
        batch.status = "processing"
        batch.error = None
        db.commit()
        try:
            pipeline = get_pipeline()
            images = db.query(Image).filter(Image.batch_id == batch_id).all()
            for image in images:
                _process_image(db, pipeline, batch, image)
            batch.status = "done"
            batch.processed_at = datetime.now(timezone.utc)
            db.commit()
        except Exception as exc:
            batch.status = "error"
            batch.error = str(exc)
            db.commit()


def process_single_image(
    db: Session,
    user_id: int,
    source_type: str,
    source_path: str,
    relative_path: str,
    name: str = "single",
    meta: Optional[dict[str, Any]] = None,
) -> Batch:
    batch = create_batch(
        db,
        user_id=user_id,
        source_type=source_type,
        source_path=source_path,
        files=[(relative_path, Path(source_path) / relative_path)],
        name=name,
        meta=meta,
    )
    process_batch(batch.id)
    db.refresh(batch)
    return batch
