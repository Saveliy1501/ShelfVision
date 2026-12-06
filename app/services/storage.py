"""Локальное хранение загрузок и безопасная работа с путями."""
from __future__ import annotations

import re
import shutil
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Iterable, List, Tuple

from fastapi import UploadFile

from ..config import MAX_UPLOAD_MB, UPLOAD_DIR

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def safe_relative_path(value: str) -> str:
    normalized = str(value).replace("\\", "/").lstrip("/")
    parts = [part for part in PurePosixPath(normalized).parts if part not in ("", ".")]
    if any(part == ".." for part in parts):
        raise ValueError("Недопустимый путь")
    return "/".join(parts)


def new_batch_dir() -> Path:
    path = UPLOAD_DIR / uuid.uuid4().hex
    path.mkdir(parents=True, exist_ok=True)
    return path


def _safe_filename(name: str) -> str:
    name = Path(name).name
    name = re.sub(r"[^A-Za-z0-9._()\-А-Яа-яЁё ]+", "_", name)
    return name or "image.jpg"


async def save_upload(file: UploadFile, directory: Path, relative_path: str | None = None) -> Tuple[str, Path]:
    rel = safe_relative_path(relative_path or file.filename or "image.jpg")
    target = directory / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    size = 0
    limit = MAX_UPLOAD_MB * 1024 * 1024
    with open(target, "wb") as handle:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                raise ValueError(f"Файл больше {MAX_UPLOAD_MB} МБ")
            handle.write(chunk)
    return rel, target


async def save_files(files: Iterable[UploadFile], directory: Path, relative_paths: Iterable[str] | None = None) -> List[Tuple[str, Path]]:
    paths = list(relative_paths or [])
    result: List[Tuple[str, Path]] = []
    for index, file in enumerate(files):
        relative = paths[index] if index < len(paths) and paths[index] else file.filename
        result.append(await save_upload(file, directory, relative))
    return result


def extract_zip(file: UploadFile, directory: Path) -> List[Tuple[str, Path]]:
    archive = directory / f"upload_{uuid.uuid4().hex}.zip"
    with open(archive, "wb") as handle:
        shutil.copyfileobj(file.file, handle)
    result: List[Tuple[str, Path]] = []
    with zipfile.ZipFile(archive) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            try:
                rel = safe_relative_path(info.filename)
            except ValueError:
                continue
            if Path(rel).suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            target = directory / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            result.append((rel, target))
    archive.unlink(missing_ok=True)
    return result


def iter_images(root: Path, recursive: bool = True) -> List[Path]:
    iterator = root.rglob("*") if recursive else root.glob("*")
    return sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def copy_import_folder(source: Path, target: Path, recursive: bool = True) -> List[Tuple[str, Path]]:
    result: List[Tuple[str, Path]] = []
    for path in iter_images(source, recursive=recursive):
        rel = safe_relative_path(str(path.relative_to(source)))
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        result.append((rel, dest))
    return result
