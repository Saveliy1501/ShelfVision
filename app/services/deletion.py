"""Удаление батча, его файлов, детекций и отчётов."""
from __future__ import annotations

import shutil
from pathlib import Path

from sqlalchemy.orm import Session

from ..config import REPORT_DIR, UPLOAD_DIR
from ..models import Batch, Detection, Folder, Image, Report


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def delete_batch(db: Session, batch: Batch) -> None:
    batch_id = batch.id
    source_path = Path(batch.source_path) if batch.source_path else None

    image_ids = [
        row[0]
        for row in db.query(Image.id).filter(Image.batch_id == batch_id).all()
    ]
    if image_ids:
        db.query(Detection).filter(Detection.image_id.in_(image_ids)).delete(
            synchronize_session=False
        )
    db.query(Image).filter(Image.batch_id == batch_id).delete(synchronize_session=False)
    db.query(Folder).filter(Folder.batch_id == batch_id).delete(synchronize_session=False)

    reports = db.query(Report).filter(Report.batch_id == batch_id).all()
    for report in reports:
        report_path = Path(report.file_path)
        if _inside(report_path, REPORT_DIR):
            report_path.unlink(missing_ok=True)
        db.delete(report)

    db.delete(batch)
    db.commit()

    if source_path is not None and _inside(source_path, UPLOAD_DIR):
        shutil.rmtree(source_path, ignore_errors=True)
