"""Просмотр батчей, дерева папок и результатов."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import client_ip, get_current_user
from ..models import Batch, Image, User
from ..schemas import BatchOut
from ..services.access import get_accessible_batch
from ..services.audit import log_action
from ..services.deletion import delete_batch as remove_batch
from ..services.stats import (
    batch_summary,
    folder_counts,
    folder_hierarchy,
    folder_tree,
    visible_batch_ids,
)

router = APIRouter(prefix="/api/batches", tags=["batches"])


@router.get("")
def list_batches(
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    query = db.query(Batch).order_by(Batch.created_at.desc())
    batch_ids = visible_batch_ids(db, user)
    if batch_ids is not None:
        query = query.filter(Batch.id.in_(batch_ids)) if batch_ids else query.filter(Batch.id < 0)
    return [BatchOut.model_validate(batch) for batch in query.limit(limit).all()]


@router.get("/{batch_id}")
def get_batch(
    batch_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    batch = get_accessible_batch(db, batch_id, user)
    return {
        "batch": BatchOut.model_validate(batch),
        "summary": batch_summary(db, batch_id),
        "folders": folder_tree(db, batch_id),
    }


@router.get("/{batch_id}/status")
def batch_status(
    batch_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    batch = get_accessible_batch(db, batch_id, user)
    return {
        "batch_id": batch.id,
        "status": batch.status,
        "error": batch.error,
        "processed_at": batch.processed_at,
    }


@router.get("/{batch_id}/tree")
def batch_tree(
    batch_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    get_accessible_batch(db, batch_id, user)
    return folder_tree(db, batch_id)


@router.get("/{batch_id}/stats")
def batch_stats(
    batch_id: int,
    folder_id: int | None = None,
    recursive: bool = True,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    get_accessible_batch(db, batch_id, user)
    if folder_id is None:
        return {
            "summary": batch_summary(db, batch_id),
            "brands": folder_counts(db, batch_id, folder_id=None, recursive=recursive),
        }
    data = folder_hierarchy(db, batch_id, folder_id=folder_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Папка не найдена")
    return {
        "summary": data["selected"]["recursive"],
        "brands": data["selected"]["recursive"]["brands"],
        "hierarchy": data,
    }


@router.get("/{batch_id}/images")
def batch_images(
    batch_id: int,
    limit: int = Query(500, ge=1, le=2000),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    get_accessible_batch(db, batch_id, user)
    rows = (
        db.query(Image)
        .filter(Image.batch_id == batch_id)
        .order_by(Image.relative_path)
        .limit(limit)
        .all()
    )
    return [
        {
            "id": image.id,
            "relative_path": image.relative_path,
            "filename": image.filename,
            "status": image.status,
            "width": image.width,
            "height": image.height,
            "error": image.error,
            "folder_id": image.folder_id,
            "annotated_url": f"/api/images/{image.id}/annotated",
        }
        for image in rows
    ]


@router.delete("/{batch_id}", status_code=204)
def delete_batch_endpoint(
    batch_id: int,
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    batch = get_accessible_batch(db, batch_id, user)
    log_action(
        db,
        user,
        "delete_batch",
        "batch",
        batch.id,
        client_ip(request),
        {"name": batch.name},
    )
    remove_batch(db, batch)
    return Response(status_code=204)
