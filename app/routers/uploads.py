"""Загрузка одного фото, набора файлов, ZIP и серверной папки."""
from __future__ import annotations

from pathlib import Path
from typing import List

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session

from ..config import IMPORT_ROOT
from ..db import get_db
from ..deps import client_ip, get_current_user
from ..models import Batch, User
from ..schemas import BatchOut, PathImportRequest
from ..services.access import get_accessible_batch
from ..services.audit import log_action
from ..services.processing import create_batch, process_batch
from ..services.stats import batch_summary
from ..services.storage import (
    copy_import_folder,
    extract_zip,
    new_batch_dir,
    save_files,
    save_upload,
)

router = APIRouter(prefix="/api/uploads", tags=["uploads"])


def _meta(store: str | None, date: str | None) -> dict:
    return {key: value for key, value in {"store": store, "date": date}.items() if value}


@router.post("/photo")
async def upload_photo(
    request: Request,
    file: UploadFile = File(...),
    batch_name: str | None = Form(None),
    store: str | None = Form(None),
    date: str | None = Form(None),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    batch_dir = new_batch_dir()
    relative, _ = await save_upload(file, batch_dir)
    batch = create_batch(
        db,
        user_id=user.id,
        source_type="single",
        source_path=str(batch_dir),
        files=[(relative, batch_dir / relative)],
        name=batch_name or file.filename or "single",
        meta=_meta(store, date),
    )
    log_action(db, user, "upload_single", "batch", batch.id, client_ip(request))
    db.commit()
    process_batch(batch.id)
    db.refresh(batch)
    return {
        "batch": BatchOut.model_validate(batch),
        "summary": batch_summary(db, batch.id),
    }


@router.post("/photos", response_model=BatchOut)
async def upload_photos(
    request: Request,
    background: BackgroundTasks,
    files: List[UploadFile] = File(...),
    relative_paths: List[str] | None = Form(None),
    batch_name: str | None = Form(None),
    store: str | None = Form(None),
    date: str | None = Form(None),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    batch_dir = new_batch_dir()
    saved = await save_files(files, batch_dir, relative_paths)
    batch = create_batch(
        db,
        user_id=user.id,
        source_type="files",
        source_path=str(batch_dir),
        files=saved,
        name=batch_name or "photos",
        meta=_meta(store, date),
    )
    log_action(db, user, "upload_files", "batch", batch.id, client_ip(request), {"count": len(saved)})
    db.commit()
    background.add_task(process_batch, batch.id)
    return BatchOut.model_validate(batch)


@router.post("/archive", response_model=BatchOut)
async def upload_archive(
    request: Request,
    background: BackgroundTasks,
    file: UploadFile = File(...),
    batch_name: str | None = Form(None),
    store: str | None = Form(None),
    date: str | None = Form(None),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    batch_dir = new_batch_dir()
    saved = extract_zip(file, batch_dir)
    if not saved:
        raise HTTPException(status_code=400, detail="В архиве нет изображений")
    batch = create_batch(
        db,
        user_id=user.id,
        source_type="zip",
        source_path=str(batch_dir),
        files=saved,
        name=batch_name or file.filename or "archive",
        meta=_meta(store, date),
    )
    log_action(db, user, "upload_zip", "batch", batch.id, client_ip(request), {"count": len(saved)})
    db.commit()
    background.add_task(process_batch, batch.id)
    return BatchOut.model_validate(batch)


@router.post("/import-path", response_model=BatchOut)
def import_path(
    request: Request,
    payload: PathImportRequest,
    background: BackgroundTasks,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    if user.role not in {"admin", "manager"}:
        raise HTTPException(status_code=403, detail="Импорт папки доступен admin/manager")
    source = Path(payload.path).resolve()
    try:
        source.relative_to(IMPORT_ROOT.resolve())
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Путь должен быть внутри {IMPORT_ROOT}",
        ) from exc
    if not source.exists() or not source.is_dir():
        raise HTTPException(status_code=404, detail="Папка не найдена")
    batch_dir = new_batch_dir()
    saved = copy_import_folder(source, batch_dir, recursive=payload.recursive)
    if not saved:
        raise HTTPException(status_code=400, detail="В папке нет изображений")
    batch = create_batch(
        db,
        user_id=user.id,
        source_type="folder",
        source_path=str(batch_dir),
        files=saved,
        name=payload.batch_name or source.name,
        meta={"source_path": str(source)},
    )
    log_action(db, user, "import_path", "batch", batch.id, client_ip(request), {"count": len(saved)})
    db.commit()
    background.add_task(process_batch, batch.id)
    return BatchOut.model_validate(batch)


@router.get("/{batch_id}", response_model=BatchOut)
def get_upload(
    batch_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    return BatchOut.model_validate(get_accessible_batch(db, batch_id, user))
