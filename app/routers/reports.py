"""Отчёты руководству: PDF и XLSX."""
from __future__ import annotations

from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import client_ip, require_role
from ..models import Report, User
from ..schemas import ReportOut, ReportRequest
from ..services.audit import log_action
from ..services.reports import create_report

router = APIRouter(prefix="/api/reports", tags=["reports"])


@router.post("", response_model=ReportOut)
def make_report(
    request: Request,
    payload: ReportRequest,
    db: Session = Depends(get_db),
    user: User = Depends(require_role("manager")),
):
    try:
        report = create_report(
            db,
            user_id=user.id,
            batch_id=payload.batch_id,
            folder_id=payload.folder_id,
            report_type=payload.report_type,
            period_start=payload.period_start,
            period_end=payload.period_end,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    log_action(db, user, "create_report", "report", report.id, client_ip(request))
    db.commit()
    return report


@router.get("", response_model=list[ReportOut])
def list_reports(
    db: Session = Depends(get_db),
    user: User = Depends(require_role("manager")),
):
    return db.query(Report).order_by(Report.created_at.desc()).limit(200).all()


@router.get("/{report_id}", response_model=ReportOut)
def get_report(
    report_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_role("manager")),
):
    report = db.get(Report, report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Отчёт не найден")
    return report


@router.get("/{report_id}/download")
def download_report(
    report_id: int,
    db: Session = Depends(get_db),
    user: User = Depends(require_role("manager")),
):
    report = db.get(Report, report_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Отчёт не найден")
    path = Path(report.file_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Файл отчёта отсутствует")
    media = "application/pdf" if report.report_type == "pdf" else (
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    return FileResponse(path, media_type=media, filename=path.name)
