"""Агрегаты по батчам, папкам и брендам."""
from __future__ import annotations

from collections import Counter, defaultdict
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


def _empty_stats() -> Dict[str, Any]:
    return {
        "images": 0,
        "processed": 0,
        "failed": 0,
        "facings": 0,
        "brand_counts": Counter(),
        "brand_conf_sum": 0.0,
        "detector_conf_sum": 0.0,
    }


def _merge_stats(target: Dict[str, Any], source: Dict[str, Any]) -> None:
    for key in ("images", "processed", "failed", "facings", "brand_conf_sum", "detector_conf_sum"):
        target[key] += source[key]
    target["brand_counts"].update(source["brand_counts"])


def _finalize_stats(stats: Dict[str, Any]) -> Dict[str, Any]:
    total = stats["facings"]
    brands = [
        {"brand": brand, "count": int(count)}
        for brand, count in stats["brand_counts"].most_common()
    ]
    return {
        "images": int(stats["images"]),
        "processed": int(stats["processed"]),
        "failed": int(stats["failed"]),
        "facings": int(total),
        "unique_brands": len(brands),
        "avg_brand_confidence": float(stats["brand_conf_sum"] / total) if total else 0.0,
        "avg_detector_confidence": float(stats["detector_conf_sum"] / total) if total else 0.0,
        "brands": brands,
    }


def _build_batch_stats(db: Session, batch_id: int):
    folders = db.query(Folder).filter(Folder.batch_id == batch_id).all()
    folder_map = {folder.id: folder for folder in folders}
    children: Dict[Optional[int], List[int]] = defaultdict(list)
    for folder in folders:
        children[folder.parent_id].append(folder.id)

    direct: Dict[Optional[int], Dict[str, Any]] = defaultdict(_empty_stats)
    direct[None]
    for folder_id in folder_map:
        direct[folder_id]

    image_rows = (
        db.query(Image.folder_id, Image.status, func.count(Image.id))
        .filter(Image.batch_id == batch_id)
        .group_by(Image.folder_id, Image.status)
        .all()
    )
    for folder_id, status, count in image_rows:
        stats = direct[folder_id]
        stats["images"] += int(count)
        if status == "done":
            stats["processed"] += int(count)
        elif status == "error":
            stats["failed"] += int(count)

    detection_rows = (
        db.query(
            Image.folder_id,
            Detection.brand,
            func.count(Detection.id),
            func.sum(Detection.brand_confidence),
            func.sum(Detection.detector_confidence),
        )
        .join(Detection, Detection.image_id == Image.id)
        .filter(Image.batch_id == batch_id)
        .group_by(Image.folder_id, Detection.brand)
        .all()
    )
    for folder_id, brand, count, brand_conf_sum, detector_conf_sum in detection_rows:
        stats = direct[folder_id]
        stats["facings"] += int(count)
        stats["brand_counts"][brand] += int(count)
        stats["brand_conf_sum"] += float(brand_conf_sum or 0.0)
        stats["detector_conf_sum"] += float(detector_conf_sum or 0.0)

    memo: Dict[Optional[int], Dict[str, Any]] = {}

    def aggregate(folder_id: Optional[int]) -> Dict[str, Any]:
        if folder_id in memo:
            return memo[folder_id]
        stats = _empty_stats()
        _merge_stats(stats, direct[folder_id])
        for child_id in children.get(folder_id, []):
            _merge_stats(stats, aggregate(child_id))
        memo[folder_id] = stats
        return stats

    aggregate(None)
    for folder_id in folder_map:
        aggregate(folder_id)
    return folder_map, children, direct, memo


def _node_payload(
    folder_id: Optional[int],
    folder_map: Dict[int, Folder],
    direct: Dict[Optional[int], Dict[str, Any]],
    recursive: Dict[Optional[int], Dict[str, Any]],
) -> Dict[str, Any]:
    folder = folder_map.get(folder_id) if folder_id is not None else None
    return {
        "folder_id": folder_id,
        "name": folder.name if folder is not None else "Вся папка",
        "relative_path": folder.relative_path if folder is not None else "",
        "depth": folder.depth if folder is not None else 0,
        "direct": _finalize_stats(direct.get(folder_id, _empty_stats())),
        "recursive": _finalize_stats(recursive.get(folder_id, _empty_stats())),
    }


def folder_hierarchy(
    db: Session,
    batch_id: int,
    folder_id: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """Иерархическая статистика для любой папки батча."""
    folder_map, children, direct, recursive = _build_batch_stats(db, batch_id)
    if folder_id is not None and folder_id not in folder_map:
        return None
    selected = _node_payload(folder_id, folder_map, direct, recursive)
    child_ids = children.get(folder_id, []) if folder_id is not None else children.get(None, [])
    child_payloads = [
        _node_payload(child_id, folder_map, direct, recursive)
        for child_id in sorted(child_ids, key=lambda value: folder_map[value].relative_path)
    ]

    descendants: List[Dict[str, Any]] = []
    stack = list(reversed(child_ids))
    while stack:
        current = stack.pop()
        descendants.append(_node_payload(current, folder_map, direct, recursive))
        stack.extend(reversed(children.get(current, [])))
    descendants.sort(key=lambda item: item["relative_path"])

    breadcrumbs = []
    current_id = folder_id
    while current_id is not None:
        folder = folder_map.get(current_id)
        if folder is None:
            break
        breadcrumbs.append({"folder_id": folder.id, "name": folder.name})
        current_id = folder.parent_id
    breadcrumbs.reverse()
    if folder_id is not None:
        breadcrumbs.insert(0, {"folder_id": None, "name": "Вся папка"})

    return {
        "selected": selected,
        "children": child_payloads,
        "descendants": descendants,
        "breadcrumbs": breadcrumbs,
        "series": [
            {
                "folder_id": item["folder_id"],
                "label": item["name"],
                "images": item["recursive"]["images"],
                "processed": item["recursive"]["processed"],
                "failed": item["recursive"]["failed"],
                "facings": item["recursive"]["facings"],
                "avg_brand_confidence": item["recursive"]["avg_brand_confidence"],
            }
            for item in child_payloads
        ],
    }


def folder_image_ids(db: Session, batch_id: int, folder_id: Optional[int] = None) -> List[int]:
    if folder_id is None:
        return [row[0] for row in db.query(Image.id).filter(Image.batch_id == batch_id).all()]
    return [
        row[0]
        for row in db.query(Image.id)
        .filter(Image.batch_id == batch_id, Image.folder_id.in_(_folder_descendants(db, batch_id, folder_id)))
        .all()
    ]
