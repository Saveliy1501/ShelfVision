"""Скачивание и поиск предобученных весов.

Все базовые и инициализационные веса лежат в ``weights/``. Обученные
чекпоинты остаются в ``runs/<...>/weights/`` — это результаты конкретных run'ов.
"""
from __future__ import annotations

import shutil
import urllib.request
from pathlib import Path
from typing import Dict, Optional

from .config import PROJECT_ROOT, WEIGHT_DIR

WEIGHT_URLS: Dict[str, str] = {
    "sku110k-yolo11-n640.pt": (
        "https://huggingface.co/chistopat/sku110k-yolo11-object-detector/"
        "resolve/main/weights/sku110k-yolo11-n640.pt"
    ),
    "sku110k-yolo11-s640.pt": (
        "https://huggingface.co/chistopat/sku110k-yolo11-object-detector/"
        "resolve/main/weights/sku110k-yolo11-s640.pt"
    ),
}

# Базовые веса Ultralytics, которые можно скачать в weights/.
ULTRALYTICS_WEIGHTS = {
    "yolo11n.pt",
    "yolo11s.pt",
    "yolo11m.pt",
    "yolo11l.pt",
    "yolo11x.pt",
    "rtdetr-l.pt",
    "rtdetr-x.pt",
}


def weights_dir() -> Path:
    path = PROJECT_ROOT / WEIGHT_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _download(url: str, destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url) as response, open(tmp, "wb") as handle:
        shutil.copyfileobj(response, handle)
    tmp.replace(destination)
    return destination


def _download_ultralytics(name: str) -> Optional[Path]:
    destination = weights_dir() / name
    if destination.exists():
        return destination
    try:
        from ultralytics.utils.downloads import attempt_download_asset

        downloaded = Path(attempt_download_asset(str(destination)))
    except Exception as exc:
        print(f"[warn] не удалось скачать {name}: {exc}")
        return None
    return downloaded if downloaded.exists() else None


def ensure_weight(name_or_path: str | Path) -> Optional[Path]:
    """Возвращает локальный путь к весам, скачивая известные файлы в ``weights/``.

    Поиск идёт в таком порядке:
    1. путь как есть;
    2. ``PROJECT_ROOT/<path>``;
    3. ``weights/<имя>``;
    4. текущая директория (совместимость со старыми запусками).
    """
    path = Path(name_or_path)
    if path.exists():
        return path.resolve()
    if path.is_absolute():
        return None

    name = path.name
    for candidate in (
        PROJECT_ROOT / path,
        weights_dir() / name,
        Path.cwd() / path,
    ):
        if candidate.exists():
            return candidate.resolve()

    if name in WEIGHT_URLS:
        return _download(WEIGHT_URLS[name], weights_dir() / name)
    if name in ULTRALYTICS_WEIGHTS:
        return _download_ultralytics(name)
    return None


def download_sku110k_weights() -> Dict[str, str]:
    """Скачивает оба варианта весов SKU-110K и возвращает пути."""
    result: Dict[str, str] = {}
    for name in WEIGHT_URLS:
        path = ensure_weight(name)
        if path is not None:
            result[name] = str(path)
    return result


def download_base_weights() -> Dict[str, str]:
    """Скачивает базовые веса YOLO11/RT-DETR в ``weights/``."""
    result: Dict[str, str] = {}
    for name in ("yolo11n.pt", "yolo11s.pt", "rtdetr-l.pt"):
        path = _download_ultralytics(name)
        if path is not None:
            result[name] = str(path)
    return result
