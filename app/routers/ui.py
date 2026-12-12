"""Минимальный HTML-интерфейс."""
from __future__ import annotations

from pathlib import Path
from typing import List

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import RedirectResponse
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import AuditLog, Batch, Image as ImageModel, Report, User
from ..services.access import get_accessible_batch
from ..services.audit import log_action
from ..services.deletion import delete_batch as remove_batch
from ..services.processing import create_batch, process_batch
from ..services.reports import create_report
from ..services.stats import (
    batch_summary,
    folder_hierarchy,
    folder_image_ids,
    folder_tree,
    overall_summary,
    visible_batch_ids,
)
from ..services.storage import extract_zip, new_batch_dir, save_files
from ..templating import templates
from ..ui_deps import get_ui_user

router = APIRouter(include_in_schema=False)


@router.get("/")
def root(request: Request):
    if request.cookies.get("access_token"):
        return RedirectResponse("/ui")
    return RedirectResponse("/login")


@router.get("/login")
def login_page(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="login.html",
        context={"request": request},
    )


@router.get("/ui")
def dashboard(
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(get_ui_user),
):
    batch_ids = visible_batch_ids(db, user)
    query = db.query(Batch).order_by(Batch.created_at.desc())
    if batch_ids is not None:
        query = query.filter(Batch.id.in_(batch_ids)) if batch_ids else query.filter(Batch.id < 0)
    batches = query.limit(50).all()
    summary = overall_summary(db, batch_ids)
    return templates.TemplateResponse(
        request=request,
        name="dashboard.html",
        context={
            "request": request,
            "user": user,
            "summary": summary,
            "batches": batches,
            "brands_json": summary["brands"],
        },
    )


@router.post("/ui/upload")
async def ui_upload(
    request: Request,
    background: BackgroundTasks,
    files: List[UploadFile] = File(...),
    batch_name: str = Form(""),
    store: str = Form(""),
    date: str = Form(""),
    db: Session = Depends(get_db),
    user: User = Depends(get_ui_user),
):
    batch_dir = new_batch_dir()
    saved = await save_files(files, batch_dir)
    batch = create_batch(
        db,
        user_id=user.id,
        source_type="ui",
        source_path=str(batch_dir),
        files=saved,
        name=batch_name or "загрузка",
        meta={key: value for key, value in {"store": store, "date": date}.items() if value},
    )
    log_action(db, user, "upload_ui", "batch", batch.id, request.client.host if request.client else "")
    db.commit()
    background.add_task(process_batch, batch.id)
    return RedirectResponse(f"/ui/batches/{batch.id}", status_code=303)


@router.post("/ui/upload-zip")
async def ui_upload_zip(
    request: Request,
    background: BackgroundTasks,
    file: UploadFile = File(...),
    batch_name: str = Form(""),
    db: Session = Depends(get_db),
    user: User = Depends(get_ui_user),
):
    batch_dir = new_batch_dir()
    saved = extract_zip(file, batch_dir)
    batch = create_batch(
        db,
        user_id=user.id,
        source_type="zip",
        source_path=str(batch_dir),
        files=saved,
        name=batch_name or file.filename or "архив",
        meta={},
    )
    log_action(db, user, "upload_zip_ui", "batch", batch.id, request.client.host if request.client else "")
    db.commit()
    background.add_task(process_batch, batch.id)
    return RedirectResponse(f"/ui/batches/{batch.id}", status_code=303)


@router.get("/ui/batches/{batch_id}")
def batch_page(
    request: Request,
    batch_id: int,
    folder_id: int | None = None,
    db: Session = Depends(get_db),
    user: User = Depends(get_ui_user),
):
    batch = get_accessible_batch(db, batch_id, user)
    hierarchy = folder_hierarchy(db, batch_id, folder_id=folder_id)
    if hierarchy is None:
        raise HTTPException(status_code=404, detail="Папка не найдена")
    image_ids = folder_image_ids(db, batch_id, folder_id=folder_id)
    images = (
        db.query(ImageModel)
        .filter(ImageModel.batch_id == batch_id, ImageModel.id.in_(image_ids))
        .order_by(ImageModel.relative_path)
        .limit(100)
        .all()
        if image_ids
        else []
    )
    selected = hierarchy["selected"]["recursive"]
    summary = {
        "total_images": selected["images"],
        "processed_images": selected["processed"],
        "failed_images": selected["failed"],
        "total_facings": selected["facings"],
        "avg_brand_confidence": selected["avg_brand_confidence"],
        "brands": selected["brands"],
    }
    return templates.TemplateResponse(
        request=request,
        name="batch.html",
        context={
            "request": request,
            "user": user,
            "batch": batch,
            "summary": summary,
            "folders": folder_tree(db, batch_id),
            "hierarchy": hierarchy,
            "selected": hierarchy["selected"],
            "images": images,
            "brands_json": selected["brands"],
            "children_json": hierarchy["series"],
        },
    )


@router.post("/ui/batches/{batch_id}/delete")
def ui_delete_batch(
    request: Request,
    batch_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(get_ui_user),
):
    batch = get_accessible_batch(db, batch_id, user)
    log_action(
        db,
        user,
        "delete_batch_ui",
        "batch",
        batch.id,
        request.client.host if request.client else "",
        {"name": batch.name},
    )
    remove_batch(db, batch)
    return RedirectResponse("/ui", status_code=303)


@router.get("/ui/reports")
def reports_page(
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(get_ui_user),
):
    batch_ids = visible_batch_ids(db, user)
    batch_query = db.query(Batch).order_by(Batch.created_at.desc())
    if batch_ids is not None:
        batch_query = batch_query.filter(Batch.id.in_(batch_ids)) if batch_ids else batch_query.filter(Batch.id < 0)
    reports = (
        db.query(Report).order_by(Report.created_at.desc()).limit(100).all()
        if user.role in {"admin", "manager"}
        else []
    )
    return templates.TemplateResponse(
        request=request,
        name="reports.html",
        context={
            "request": request,
            "user": user,
            "batches": batch_query.limit(100).all(),
            "reports": reports,
        },
    )


@router.post("/ui/reports")
def ui_create_report(
    request: Request,
    batch_id: int = Form(...),
    folder_id: int | None = Form(None),
    report_type: str = Form("pdf"),
    db: Session = Depends(get_db),
    user: User = Depends(get_ui_user),
):
    if user.role not in {"admin", "manager"}:
        return RedirectResponse("/ui/reports", status_code=303)
    report = create_report(db, user.id, batch_id=batch_id, folder_id=folder_id, report_type=report_type)
    log_action(db, user, "create_report_ui", "report", report.id, request.client.host if request.client else "")
    db.commit()
    return RedirectResponse(f"/api/reports/{report.id}/download", status_code=303)


@router.get("/ui/admin")
def admin_page(
    request: Request,
    db: Session = Depends(get_db),
    user: User = Depends(get_ui_user),
):
    if user.role != "admin":
        return RedirectResponse("/ui", status_code=303)
    return templates.TemplateResponse(
        request=request,
        name="admin.html",
        context={
            "request": request,
            "user": user,
            "users": db.query(User).order_by(User.created_at).all(),
            "audit": db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(100).all(),
        },
    )
