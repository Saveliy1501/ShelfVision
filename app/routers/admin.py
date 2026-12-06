"""Администрирование пользователей и аудит."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import client_ip, require_role
from ..models import AuditLog, User
from ..schemas import UserCreate, UserOut, UserUpdate
from ..security import hash_password
from ..services.audit import log_action

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/users", response_model=list[UserOut])
def list_users(
    db: Session = Depends(get_db),
    user: User = Depends(require_role("admin")),
):
    return db.query(User).order_by(User.created_at).all()


@router.post("/users", response_model=UserOut)
def create_user(
    request: Request,
    payload: UserCreate,
    db: Session = Depends(get_db),
    user: User = Depends(require_role("admin")),
):
    email = payload.email.lower().strip()
    if db.query(User).filter(User.email == email).first():
        raise HTTPException(status_code=409, detail="Пользователь уже существует")
    created = User(
        email=email,
        password_hash=hash_password(payload.password),
        role=payload.role,
        is_active=True,
    )
    db.add(created)
    db.commit()
    db.refresh(created)
    log_action(db, user, "create_user", "user", created.id, client_ip(request), {"role": created.role})
    db.commit()
    return created


@router.patch("/users/{user_id}", response_model=UserOut)
def update_user(
    request: Request,
    user_id: int,
    payload: UserUpdate,
    db: Session = Depends(get_db),
    user: User = Depends(require_role("admin")),
):
    target = db.get(User, user_id)
    if target is None:
        raise HTTPException(status_code=404, detail="Пользователь не найден")
    if payload.role is not None:
        target.role = payload.role
    if payload.is_active is not None:
        target.is_active = payload.is_active
    db.commit()
    db.refresh(target)
    log_action(
        db,
        user,
        "update_user",
        "user",
        target.id,
        client_ip(request),
        {"role": target.role, "is_active": target.is_active},
    )
    db.commit()
    return target


@router.get("/audit")
def audit_logs(
    limit: int = 200,
    db: Session = Depends(get_db),
    user: User = Depends(require_role("admin")),
):
    rows = db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(limit).all()
    return [
        {
            "id": row.id,
            "user_id": row.user_id,
            "action": row.action,
            "entity": row.entity,
            "entity_id": row.entity_id,
            "ip": row.ip,
            "details": row.details,
            "created_at": row.created_at,
        }
        for row in rows
    ]
