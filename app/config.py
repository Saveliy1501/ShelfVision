"""Настройки приложения из переменных окружения."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.getenv("SHELFVISION_DATA_DIR", PROJECT_ROOT / "data")).resolve()
UPLOAD_DIR = Path(os.getenv("SHELFVISION_UPLOAD_DIR", DATA_DIR / "uploads")).resolve()
REPORT_DIR = Path(os.getenv("SHELFVISION_REPORT_DIR", DATA_DIR / "reports")).resolve()
IMPORT_ROOT = Path(os.getenv("SHELFVISION_IMPORT_ROOT", DATA_DIR / "import")).resolve()

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+psycopg://shelfvision:shelfvision@db:5432/shelfvision",
)
JWT_SECRET = os.getenv("JWT_SECRET", "change-me-to-a-long-random-string-please")
JWT_ALGORITHM = "HS256"
ACCESS_TOKEN_MINUTES = int(os.getenv("ACCESS_TOKEN_MINUTES", "720"))

DETECTOR_WEIGHTS = Path(
    os.getenv("DETECTOR_WEIGHTS", PROJECT_ROOT / "weights" / "detector_final.pt")
)
CLASSIFIER_WEIGHTS = Path(
    os.getenv("CLASSIFIER_WEIGHTS", PROJECT_ROOT / "weights" / "classifier_final.pt")
)
DETECTOR_CONF = float(os.getenv("DETECTOR_CONF", "0.25"))
DETECTOR_IOU = float(os.getenv("DETECTOR_IOU", "0.6"))
DETECTOR_DEDUPE_IOU = float(os.getenv("DETECTOR_DEDUPE_IOU", "0.50"))
DETECTOR_CONTAINMENT = float(os.getenv("DETECTOR_CONTAINMENT", "0.60"))
MAX_DETECTIONS = int(os.getenv("MAX_DETECTIONS", "300"))
DETECTOR_IMGSZ = int(os.getenv("DETECTOR_IMGSZ", "640"))
CROP_SIZE = int(os.getenv("CROP_SIZE", "512"))
CLASSIFIER_BATCH_SIZE = int(os.getenv("CLASSIFIER_BATCH_SIZE", "16"))
BRAND_CONFIDENCE = float(os.getenv("BRAND_CONFIDENCE", "0.60"))
BRAND_MARGIN = float(os.getenv("BRAND_MARGIN", "0.15"))

ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "admin@shelfvision.ru")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin12345")
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "50"))

for directory in (DATA_DIR, UPLOAD_DIR, REPORT_DIR, IMPORT_ROOT):
    directory.mkdir(parents=True, exist_ok=True)
