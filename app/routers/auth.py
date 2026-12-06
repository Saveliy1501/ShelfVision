"""Аутентификация."""
from __future__ import annotations

from fastapi import APIRouter, Depends, Form, HTTPException, Request, status
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import client_ip, get_current_user
from ..models import User
from ..schemas import LoginRequest, TokenResponse, UserOut
from ..security import create_access_token, verify_password
from ..services.audit import log_action

router = APIRouter(tags=["auth"])


def _authenticate(db: Session, email: str, password: str) -> User:
    user = db.query(User).filter(User.email == email.lower().strip()).first()
    if user is None or not user.is_active or not verify_password(password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Неверный email или пароль",
        )
    return user


@router.post("/api/auth/login", response_model=TokenResponse)
def api_login(payload: LoginRequest, request: Request, db: Session = Depends(get_db)):
    user = _authenticate(db, payload.email, payload.password)
    log_action(db, user, "login", "user", user.id, client_ip(request))
    db.commit()
    return TokenResponse(
        access_token=create_access_token(user.id, user.role, user.email),
        role=user.role,
    )


@router.post("/auth/login")
def form_login(
    request: Request,
    email: str = Form(...),
    password: str = Form(...),
    db: Session = Depends(get_db),
):
    user = _authenticate(db, email, password)
    log_action(db, user, "login", "user", user.id, client_ip(request))
    db.commit()
    response = RedirectResponse(url="/ui", status_code=status.HTTP_303_SEE_OTHER)
    response.set_cookie(
        "access_token",
        create_access_token(user.id, user.role, user.email),
        httponly=True,
        samesite="lax",
    )
    return response


@router.get("/logout")
def logout():
    response = RedirectResponse(url="/login", status_code=status.HTTP_303_SEE_OTHER)
    response.delete_cookie("access_token")
    return response


@router.get("/api/auth/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)):
    return user
