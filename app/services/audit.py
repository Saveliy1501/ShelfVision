"""Аудит действий пользователей."""
from __future__ import annotations

from typing import Any, Optional

from sqlalchemy.orm import Session

from ..models import AuditLog, User


def log_action(
    db: Session,
    user: Optional[User],
    action: str,
    entity: Optional[str] = None,
    entity_id: Optional[str] = None,
    ip: str = "",
    details: Optional[dict[str, Any]] = None,
) -> None:
    db.add(
        AuditLog(
            user_id=user.id if user else None,
            action=action,
            entity=entity,
            entity_id=str(entity_id) if entity_id is not None else None,
            ip=ip or None,
            details=details,
        )
    )
