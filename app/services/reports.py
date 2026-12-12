"""PDF/XLSX-отчёты по батчу или всему приложению."""
from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from openpyxl import Workbook
from openpyxl.styles import Font
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image as PdfImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from sqlalchemy.orm import Session

from ..config import REPORT_DIR
from ..models import Batch, Report
from .stats import batch_summary, folder_hierarchy, folder_tree, overall_summary


def _flatten_folders(nodes: List[Dict[str, Any]], depth: int = 0) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for node in nodes:
        rows.append(
            {
                "folder": f"{'  ' * depth}{node['name']}",
                "path": node["relative_path"],
                "count": node["count"],
            }
        )
        rows.extend(_flatten_folders(node.get("children", []), depth + 1))
    return rows


def _flatten_hierarchy(hierarchy: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for item in hierarchy.get("descendants", []):
        stats = item["recursive"]
        rows.append(
            {
                "folder": item["name"],
                "path": item["relative_path"],
                "count": stats["facings"],
                "images": stats["images"],
                "processed": stats["processed"],
                "failed": stats["failed"],
                "avg_confidence": stats["avg_brand_confidence"],
            }
        )
    return rows


def build_report_data(db: Session, batch_id: Optional[int], folder_id: Optional[int]) -> Dict[str, Any]:
    if batch_id is not None:
        batch = db.get(Batch, batch_id)
        if batch is None:
            raise ValueError("Батч не найден")
        if folder_id is not None:
            hierarchy = folder_hierarchy(db, batch_id, folder_id=folder_id)
            if hierarchy is None:
                raise ValueError("Папка не найдена")
            selected = hierarchy["selected"]
            recursive = selected["recursive"]
            summary = {
                "total_batches": 1,
                "total_images": recursive["images"],
                "processed_images": recursive["processed"],
                "failed_images": recursive["failed"],
                "total_facings": recursive["facings"],
                "brands": recursive["brands"],
                "avg_brand_confidence": recursive["avg_brand_confidence"],
            }
            folders = _flatten_hierarchy(hierarchy)
            title = f"Отчёт по папке: {selected['relative_path'] or selected['name']}"
        else:
            summary = batch_summary(db, batch_id)
            hierarchy = folder_hierarchy(db, batch_id, folder_id=None)
            folders = _flatten_hierarchy(hierarchy) if hierarchy is not None else []
            title = f"Отчёт по батчу: {batch.name}"
    else:
        summary = overall_summary(db)
        folders = []
        title = "Сводный отчёт ShelfVision"
    return {
        "title": title,
        "summary": summary,
        "brands": summary.get("brands", []),
        "folders": folders,
    }


def _register_font() -> str:
    try:
        import matplotlib

        font_path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        if font_path.exists():
            pdfmetrics.registerFont(TTFont("DejaVuSans", str(font_path)))
            return "DejaVuSans"
    except Exception:
        pass
    return "Helvetica"


def _chart_image(brands: List[Dict[str, Any]]) -> Optional[Path]:
    if not brands:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [item["brand"] for item in brands[:12]]
    values = [item["count"] for item in brands[:12]]
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.bar(labels, values, color="#2f7ed8")
    ax.set_ylabel("Фейсинги")
    ax.set_title("Распределение по брендам")
    ax.tick_params(axis="x", rotation=35)
    fig.tight_layout()
    path = Path(tempfile.gettempdir()) / f"shelfvision_chart_{uuid.uuid4().hex}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def generate_pdf(data: Dict[str, Any], output: Path) -> Path:
    font = _register_font()
    styles = getSampleStyleSheet()
    styles["Title"].fontName = font
    styles["BodyText"].fontName = font
    doc = SimpleDocTemplate(
        str(output),
        pagesize=A4,
        rightMargin=1.5 * cm,
        leftMargin=1.5 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )
    story = [Paragraph(data["title"], styles["Title"]), Spacer(1, 0.4 * cm)]
    summary = data["summary"]
    summary_rows = [
        ["Показатель", "Значение"],
        ["Батчей", summary.get("total_batches", "—")],
        ["Изображений", summary.get("total_images", "—")],
        ["Фейсингов", summary.get("total_facings", "—")],
        ["Средняя уверенность", f"{summary.get('avg_brand_confidence', 0):.3f}"],
    ]
    table = Table(summary_rows, colWidths=[8 * cm, 6 * cm])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f7ed8")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, -1), font),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f2f6fb")]),
            ]
        )
    )
    story.extend([table, Spacer(1, 0.5 * cm)])
    chart = _chart_image(data["brands"])
    if chart:
        story.extend([PdfImage(str(chart), width=16 * cm, height=7 * cm), Spacer(1, 0.4 * cm)])
    if data["brands"]:
        rows = [["Бренд", "Фейсинги"]] + [
            [item["brand"], item["count"]] for item in data["brands"]
        ]
        brand_table = Table(rows, colWidths=[10 * cm, 4 * cm], repeatRows=1)
        brand_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f7ed8")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, -1), font),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ]
            )
        )
        story.extend([Paragraph("Бренды", styles["Heading2"]), brand_table, Spacer(1, 0.4 * cm)])
    if data["folders"]:
        rows = [["Папка", "Путь", "Фото", "Фейсинги", "Ср. conf."]] + [
            [
                item["folder"],
                item["path"],
                item.get("images", ""),
                item["count"],
                f"{item.get('avg_confidence', 0):.2f}",
            ]
            for item in data["folders"][:100]
        ]
        folder_table = Table(rows, colWidths=[4 * cm, 6 * cm, 1.7 * cm, 2.3 * cm, 2.2 * cm], repeatRows=1)
        folder_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2f7ed8")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, -1), font),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                ]
            )
        )
        story.extend([Paragraph("Папки", styles["Heading2"]), folder_table])
    doc.build(story)
    if chart:
        chart.unlink(missing_ok=True)
    return output


def generate_xlsx(data: Dict[str, Any], output: Path) -> Path:
    wb = Workbook()
    ws = wb.active
    ws.title = "Сводка"
    ws["A1"] = data["title"]
    ws["A1"].font = Font(bold=True, size=14)
    summary = data["summary"]
    rows = [
        ("Батчей", summary.get("total_batches", "")),
        ("Изображений", summary.get("total_images", "")),
        ("Фейсингов", summary.get("total_facings", "")),
        ("Средняя уверенность", summary.get("avg_brand_confidence", "")),
    ]
    for index, (key, value) in enumerate(rows, start=3):
        ws.cell(row=index, column=1, value=key)
        ws.cell(row=index, column=2, value=value)

    brands = wb.create_sheet("Бренды")
    brands.append(["Бренд", "Фейсинги"])
    for item in data["brands"]:
        brands.append([item["brand"], item["count"]])

    folders = wb.create_sheet("Папки")
    folders.append(["Папка", "Путь", "Фото", "Фейсинги", "Ср. confidence"])
    for item in data["folders"]:
        folders.append([
            item["folder"],
            item["path"],
            item.get("images", ""),
            item["count"],
            item.get("avg_confidence", ""),
        ])

    wb.save(output)
    return output


def create_report(
    db: Session,
    user_id: int,
    batch_id: Optional[int],
    folder_id: Optional[int],
    report_type: str,
    period_start: Optional[str] = None,
    period_end: Optional[str] = None,
) -> Report:
    data = build_report_data(db, batch_id, folder_id)
    suffix = "pdf" if report_type == "pdf" else "xlsx"
    output = REPORT_DIR / f"report_{uuid.uuid4().hex}.{suffix}"
    if suffix == "pdf":
        generate_pdf(data, output)
    else:
        generate_xlsx(data, output)
    report = Report(
        report_type=suffix,
        batch_id=batch_id,
        folder_id=folder_id,
        period_start=period_start,
        period_end=period_end,
        file_path=str(output),
        created_by=user_id,
    )
    db.add(report)
    db.commit()
    db.refresh(report)
    return report
