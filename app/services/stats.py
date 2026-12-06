"""Агрегаты по батчам, папкам и брендам."""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence

from sqlalchemy import func
from sqlalchemy.orm import Session

from ..models import Batch, Detection, Folder, Image, User


def visible_batch_ids(db: Session, user: User) -> Optional[List[int]]:
    if user.role in {"admin", "manager"}:
        return None
    return [row[0] for row in db.query(Batch.id).filter(Batch.created_by == user.id).all()]


def _apply_batch_scope(query, batch_ids: Optional[Sequence[int]]):
    if batch_ids is not None:
        return query.filter(Batch.id.in_(batch_ids)) if batch_ids else query.filter(Batch.id < 0)
    return query


def batch_summary(db: Session, batch_id: int) -> Dict[str, Any]:
    total_images = db.query(func.count(Image.id)).filter(Image.batch_id == batch_id).scalar() or 0
    processed = (
        db.query(func.count(Image.id))
        .filter(Image.batch_id == batch_id, Image.status == "done")
        .scalar()
        or 0
    )
    failed = (
        db.query(func.count(Image.id))
        .filter(Image.batch_id == batch_id, Image.status == "error")
        .scalar()
        or 0
    )
    detection_query = (
        db.query(Detection.brand, func.count(Detection.id))
        .join(Image, Detection.image_id == Image.id)
        .filter(Image.batch_id == batch_id)
        .group_by(Detection.brand)
    )
    brands = [
        {"brand": brand, "count": int(count)}
        for brand, count in detection_query.order_by(func.count(Detection.id).desc()).all()
    ]
    total_facings = sum(item["count"] for item in brands)
    avg_confidence = (
        db.query(func.avg(Detection.brand_confidence))
        .join(Image, Detection.image_id == Image.id)
        .filter(Image.batch_id == batch_id)
        .scalar()
    )
    return {
        "batch_id": batch_id,
        "total_images": int(total_images),
        "processed_images": int(processed),
        "failed_images": int(failed),
        "total_facings": int(total_facings),
        "brands": brands,
        "avg_brand_confidence": float(avg_confidence or 0.0),
    }


def _folder_descendants(db: Session, batch_id: int, folder_id: Optional[int]) -> List[int]:
    folders = db.query(Folder).filter(Folder.batch_id == batch_id).all()
    if folder_id is None:
        return [folder.id for folder in folders]
    children: Dict[Optional[int], List[int]] = defaultdict(list)
    for folder in folders:
        children[folder.parent_id].append(folder.id)
    result: List[int] = []
    stack = [folder_id]
    while stack:
        current = stack.pop()
        result.append(current)
        stack.extend(children.get(current, []))
    return result


def folder_counts(
    db: Session,
    batch_id: int,
    folder_id: Optional[int] = None,
    recursive: bool = True,
) -> List[Dict[str, Any]]:
    query = db.query(Image.id).filter(Image.batch_id == batch_id)
    if folder_id is not None:
        if recursive:
            query = query.filter(Image.folder_id.in_(_folder_descendants(db, batch_id, folder_id)))
        else:
            query = query.filter(Image.folder_id == folder_id)
    image_ids = [row[0] for row in query.all()]
    if not image_ids:
        return []
    rows = (
        db.query(Detection.brand, func.count(Detection.id))
        .filter(Detection.image_id.in_(image_ids))
        .group_by(Detection.brand)
        .order_by(func.count(Detection.id).desc())
        .all()
    )
    return [{"brand": brand, "count": int(count)} for brand, count in rows]


def folder_tree(db: Session, batch_id: int) -> List[Dict[str, Any]]:
    folders = (
        db.query(Folder)
        .filter(Folder.batch_id == batch_id)
        .order_by(Folder.depth, Folder.relative_path)
        .all()
    )
    direct_counts: Dict[Optional[int], int] = defaultdict(int)
    rows = (
        db.query(Image.folder_id, func.count(Detection.id))
        .join(Detection, Detection.image_id == Image.id)
        .filter(Image.batch_id == batch_id)
        .group_by(Image.folder_id)
        .all()
    )
    for folder_id, count in rows:
        direct_counts[folder_id] += int(count)

    by_parent: Dict[Optional[int], List[Folder]] = defaultdict(list)
    for folder in folders:
        by_parent[folder.parent_id].append(folder)

    def build(folder: Folder) -> Dict[str, Any]:
        children = [build(child) for child in by_parent.get(folder.id, [])]
        total = direct_counts.get(folder.id, 0) + sum(child["count"] for child in children)
        return {
            "folder_id": folder.id,
            "relative_path": folder.relative_path,
            "name": folder.name,
            "count": total,
            "children": children,
        }

    roots = [build(folder) for folder in by_parent.get(None, [])]
    root_count = direct_counts.get(None, 0)
    if root_count:
        roots.insert(
            0,
            {
                "folder_id": None,
                "relative_path": "",
                "name": "(корень)",
                "count": root_count,
                "children": [],
            },
        )
    return roots


def overall_summary(db: Session, batch_ids: Optional[Sequence[int]] = None) -> Dict[str, Any]:
    batch_query = _apply_batch_scope(db.query(Batch), batch_ids)
    total_batches = batch_query.count()
    image_query = db.query(func.count(Image.id))
    if batch_ids is not None:
        image_query = image_query.filter(Image.batch_id.in_(batch_ids)) if batch_ids else image_query.filter(Image.id < 0)
    total_images = image_query.scalar() or 0
    detection_query = db.query(func.count(Detection.id)).join(Image, Detection.image_id == Image.id)
    if batch_ids is not None:
        detection_query = (
            detection_query.filter(Image.batch_id.in_(batch_ids))
            if batch_ids
            else detection_query.filter(Image.id < 0)
        )
    total_facings = detection_query.scalar() or 0
    brand_query = (
        db.query(Detection.brand, func.count(Detection.id))
        .join(Image, Detection.image_id == Image.id)
        .group_by(Detection.brand)
        .order_by(func.count(Detection.id).desc())
    )
    if batch_ids is not None:
        brand_query = (
            brand_query.filter(Image.batch_id.in_(batch_ids))
            if batch_ids
            else brand_query.filter(Image.id < 0)
        )
    brands = [{"brand": brand, "count": int(count)} for brand, count in brand_query.all()]
    return {
        "total_batches": int(total_batches),
        "total_images": int(total_images),
        "total_facings": int(total_facings),
        "brands": brands,
    }


def timeseries(db: Session, batch_ids: Optional[Sequence[int]] = None, days: int = 30) -> List[Dict[str, Any]]:
    query = (
        db.query(func.date(Batch.created_at), func.count(Detection.id))
        .join(Image, Image.batch_id == Batch.id)
        .join(Detection, Detection.image_id == Image.id)
        .group_by(func.date(Batch.created_at))
        .order_by(func.date(Batch.created_at))
    )
    if batch_ids is not None:
        query = query.filter(Batch.id.in_(batch_ids)) if batch_ids else query.filter(Batch.id < 0)
    return [
        {"date": str(day), "count": int(count)}
        for day, count in query.all()
    ][-days:]
