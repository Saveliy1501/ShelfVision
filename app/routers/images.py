"""Отдача загруженных изображений с нарисованными рамками детекций."""
from __future__ import annotations

import io
from collections import Counter
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import Response
from PIL import Image as PILImage, ImageDraw, ImageFont
from sqlalchemy.orm import Session

from ..db import get_db
from ..deps import get_current_user
from ..models import Detection, Image as ImageModel, User
from ..services.access import get_accessible_batch

router = APIRouter(prefix="/api/images", tags=["images"])


def _font(size: int) -> ImageFont.ImageFont:
    try:
        import matplotlib

        path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans.ttf"
        if path.exists():
            return ImageFont.truetype(str(path), size=size)
    except Exception:
        pass
    return ImageFont.load_default()


@router.get("/{image_id}/annotated")
def annotated_image(
    image_id: int,
    width: int = Query(1200, ge=200, le=3000),
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    image_row = db.get(ImageModel, image_id)
    if image_row is None:
        raise HTTPException(status_code=404, detail="Изображение не найдено")
    batch = get_accessible_batch(db, image_row.batch_id, user)
    path = Path(batch.source_path or "") / image_row.relative_path
    if not path.exists():
        raise HTTPException(status_code=404, detail="Файл изображения отсутствует")

    with PILImage.open(path) as source:
        image = source.convert("RGB")
    original_width, original_height = image.size
    scale = min(1.0, float(width) / max(original_width, 1))
    if scale < 1.0:
        image = image.resize(
            (max(1, int(original_width * scale)), max(1, int(original_height * scale))),
            PILImage.Resampling.LANCZOS,
        )

    detections = db.query(Detection).filter(Detection.image_id == image_id).all()
    draw = ImageDraw.Draw(image)
    font = _font(max(11, int(13 * scale)))
    image_width, image_height = image.size
    palette = [
        (0, 170, 0),
        (30, 100, 230),
        (230, 120, 0),
        (170, 0, 170),
        (0, 150, 150),
        (150, 70, 0),
        (110, 70, 220),
        (220, 0, 70),
        (100, 120, 0),
        (0, 120, 80),
        (80, 80, 220),
    ]
    brands = sorted({detection.brand for detection in detections})
    colors = {brand: palette[index % len(palette)] for index, brand in enumerate(brands)}
    counts = Counter(detection.brand for detection in detections)

    for detection in detections:
        x1, y1, x2, y2 = (
            detection.x1 * scale,
            detection.y1 * scale,
            detection.x2 * scale,
            detection.y2 * scale,
        )
        color = colors[detection.brand]
        draw.rectangle(
            [x1, y1, x2, y2],
            outline=color,
            width=max(2, int(3 * scale)),
        )
        # ? ??????? ????? ??????? ??????? ?????????????. ?????? ?????
        # ?????????? ???????????, ? ??????????? ?????? ? ? ??????? ?????.
        label = f"{detection.brand_confidence:.2f}"
        text_box = draw.textbbox((0, 0), label, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        label_x = min(max(0, x1 + 2), max(0, image_width - text_width - 6))
        label_y = min(max(0, y1 + 2), max(0, image_height - text_height - 6))
        draw.rectangle(
            [
                label_x,
                label_y,
                min(image_width, label_x + text_width + 6),
                min(image_height, label_y + text_height + 6),
            ],
            fill=color,
        )
        draw.text(
            (label_x + 3, label_y + 2),
            label,
            fill=(255, 255, 255),
            font=font,
        )

    if brands:
        legend_font = _font(max(12, int(15 * scale)))
        columns = 2
        rows = (len(brands) + columns - 1) // columns
        line_height = max(20, int(24 * scale))
        legend_height = rows * line_height + 16
        canvas = PILImage.new("RGB", (image_width, image_height + legend_height), (255, 255, 255))
        canvas.paste(image, (0, 0))
        legend_draw = ImageDraw.Draw(canvas)
        for index, brand in enumerate(brands):
            column = index // rows
            row = index % rows
            x = 10 + column * (image_width // columns)
            y = image_height + 8 + row * line_height
            legend_draw.rectangle(
                [x, y + 3, x + 14, y + 17],
                fill=colors[brand],
            )
            legend_draw.text(
                (x + 20, y),
                f"{brand}: {counts[brand]}",
                fill=(20, 20, 20),
                font=legend_font,
            )
        image = canvas

    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=88, optimize=True)
    return Response(
        content=buffer.getvalue(),
        media_type="image/jpeg",
        headers={"Cache-Control": "no-store, max-age=0"},
    )
