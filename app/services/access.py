"""Проверка доступа к батчам."""
from __future__ import annotations

from fastapi import HTTPException, status
from sqlalchemy.orm import Session

from ..models import Batch, User


def get_accessible_batch(db: Session, batch_id: int, user: User) -> Batch:
    batch = db.get(Batch, batch_id)
    if batch is None:
        raise HTTPException(status_code=404, detail="Батч не найден")
    if user.role not in {"admin", "manager"} and batch.created_by != user.id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Нет доступа к батчу")
    return batch
