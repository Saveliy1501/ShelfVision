"""Точка входа FastAPI."""
from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from sqlalchemy import text

from .db import get_db, init_db
from .logging_config import setup_logging
from .routers import admin, auth, batches, images, reports, stats, ui, uploads

setup_logging()
logger = logging.getLogger("shelfvision")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    logger.info("ShelfVision API started")
    yield
    logger.info("ShelfVision API stopped")


app = FastAPI(title="ShelfVision", version="1.0.0", lifespan=lifespan)
app.include_router(auth.router)
app.include_router(uploads.router)
app.include_router(batches.router)
app.include_router(images.router)
app.include_router(stats.router)
app.include_router(reports.router)
app.include_router(admin.router)
app.include_router(ui.router)


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = uuid.uuid4().hex[:12]
    started = time.perf_counter()
    response = await call_next(request)
    duration_ms = (time.perf_counter() - started) * 1000
    logger.info(
        "request",
        extra={
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": response.status_code,
            "duration_ms": round(duration_ms, 2),
        },
    )
    response.headers["X-Request-ID"] = request_id
    return response


@app.get("/health", tags=["system"])
def health():
    with next(get_db()) as db:
        db.execute(text("SELECT 1"))
    return {"status": "ok"}
