"""Зависимости для HTML-интерфейса: при отсутствии входа — redirect."""
from __future__ import annotations

from fastapi import Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from .db import get_db
from .deps import get_current_user
from .models import User


def get_ui_user(
    request: Request,
    db: Session = Depends(get_db),
) -> User:
    try:
        return get_current_user(request, credentials=None, db=db)
    except HTTPException as exc:
        if exc.status_code == status.HTTP_401_UNAUTHORIZED:
            raise HTTPException(
                status_code=status.HTTP_303_SEE_OTHER,
                headers={"Location": "/login"},
            ) from exc
        raise
