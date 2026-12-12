"""Статистика и графики."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import get_current_user
from ..models import Folder, User
from ..services.access import get_accessible_batch
from ..services.stats import (
    batch_summary,
    folder_counts,
    folder_hierarchy,
    folder_tree,
    overall_summary,
    timeseries,
    visible_batch_ids,
)

router = APIRouter(prefix="/api/stats", tags=["stats"])


@router.get("/summary")
def summary(
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    batch_ids = visible_batch_ids(db, user)
    return overall_summary(db, batch_ids)


@router.get("/timeseries")
def stats_timeseries(
    days: int = Query(30, ge=1, le=365),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    batch_ids = visible_batch_ids(db, user)
    return timeseries(db, batch_ids, days=days)


@router.get("/batches/{batch_id}/brands")
def stats_batch_brands(
    batch_id: int,
    folder_id: int | None = None,
    recursive: bool = True,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    get_accessible_batch(db, batch_id, user)
    return folder_counts(db, batch_id, folder_id=folder_id, recursive=recursive)


@router.get("/batches/{batch_id}/hierarchy")
def stats_batch_hierarchy(
    batch_id: int,
    folder_id: int | None = None,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    get_accessible_batch(db, batch_id, user)
    data = folder_hierarchy(db, batch_id, folder_id=folder_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Папка не найдена")
    return data


@router.get("/batches/{batch_id}/folders")
def stats_batch_folders(
    batch_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    get_accessible_batch(db, batch_id, user)
    return folder_tree(db, batch_id)


@router.get("/folders/{folder_id}")
def stats_folder(
    folder_id: int,
    batch_id: int,
    recursive: bool = True,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    get_accessible_batch(db, batch_id, user)
    data = folder_hierarchy(db, batch_id, folder_id=folder_id)
    if data is None:
        raise HTTPException(status_code=404, detail="Папка не найдена")
    return {
        "folder_id": folder_id,
        "relative_path": data["selected"]["relative_path"],
        "brands": data["selected"]["recursive"]["brands"],
        "summary": data["selected"]["recursive"],
        "hierarchy": data,
    }
