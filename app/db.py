"""SQLAlchemy-подключение и инициализация БД."""
from __future__ import annotations

from collections.abc import Generator

from sqlalchemy import create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from .config import DATABASE_URL

connect_args = {"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, pool_pre_ping=True, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Создаёт таблицы и стартового администратора."""
    from . import models  # noqa: F401
    from .config import ADMIN_EMAIL, ADMIN_PASSWORD
    from .security import hash_password

    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        if not db.query(models.User).filter(models.User.email == ADMIN_EMAIL).first():
            db.add(
                models.User(
                    email=ADMIN_EMAIL,
                    password_hash=hash_password(ADMIN_PASSWORD),
                    role="admin",
                    is_active=True,
                )
            )
            db.commit()
