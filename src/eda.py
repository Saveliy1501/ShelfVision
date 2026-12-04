"""EDA датасета: таблицы (CSV) и графики (matplotlib, если установлен)."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List

from .dataset.validate import DatasetReport


def is_matplotlib_available() -> bool:
    try:
        import matplotlib  # noqa: F401
    except Exception:
        return False
    return True


def _write_csv(path: Path, header: List[str], rows: List[List[object]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def save_eda_tables(report: DatasetReport, out_dir: str | Path) -> List[str]:
    out_dir = Path(out_dir)
    paths: List[str] = []

    paths.append(
        str(
            _write_csv(
                out_dir / "class_distribution.csv",
                ["class", "boxes"],
                [[name, count] for name, count in report.boxes_per_class.items()],
            )
        )
    )
    paths.append(
        str(
            _write_csv(
                out_dir / "boxes_per_image.csv",
                ["split", "path", "boxes"],
                [[row["split"], row["path"], row["count"]] for row in report.boxes_per_image],
            )
        )
    )
    paths.append(
        str(
            _write_csv(
                out_dir / "image_sizes.csv",
                ["split", "path", "width", "height"],
                [
                    [row["split"], row["path"], row["width"], row["height"]]
                    for row in report.image_sizes
                ],
            )
        )
    )
    paths.append(
        str(
            _write_csv(
                out_dir / "bbox_areas.csv",
                ["normalized_area"],
                [[area] for area in report.bbox_areas],
            )
        )
    )
    paths.append(
        str(
            _write_csv(
                out_dir / "issues.csv",
                ["level", "type", "path", "message"],
                [
                    [issue["level"], issue["type"], issue["path"], issue["message"]]
                    for issue in report.issues
                ],
            )
        )
    )
    if report.duplicates:
        paths.append(
            str(
                _write_csv(
                    out_dir / "duplicates.csv",
                    ["sha256", "files"],
                    [[dup["sha256"], "; ".join(dup["files"])] for dup in report.duplicates],
                )
            )
        )
    return paths


def save_eda_plots(report: DatasetReport, out_dir: str | Path) -> List[str]:
    if not is_matplotlib_available():
        return []

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: List[str] = []

    # распределение по классам
    if report.boxes_per_class:
        fig, ax = plt.subplots(figsize=(7, 4))
        names = list(report.boxes_per_class.keys())
        values = list(report.boxes_per_class.values())
        ax.bar(range(len(names)), values, color="#3f7fbf")
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=30, ha="right")
        ax.set_ylabel("Фейсингов")
        ax.set_title("Распределение по классам")
        fig.tight_layout()
        path = out_dir / "class_distribution.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(str(path))

    # боксов на изображение
    counts = [int(row["count"]) for row in report.boxes_per_image]
    if counts:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(counts, bins=min(30, max(5, len(set(counts)))), color="#4c9a6a")
        ax.set_xlabel("Фейсингов на изображение")
        ax.set_ylabel("Изображений")
        ax.set_title("Число фейсингов на изображение")
        fig.tight_layout()
        path = out_dir / "boxes_per_image_hist.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(str(path))

    # площади боксов
    if report.bbox_areas:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(report.bbox_areas, bins=40, color="#b06a3f")
        ax.set_xlabel("Нормированная площадь бокса")
        ax.set_ylabel("Количество")
        ax.set_title("Размеры фейсингов (доля мелких объектов)")
        ax.set_yscale("log")
        fig.tight_layout()
        path = out_dir / "bbox_areas_hist.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(str(path))

    # разрешения изображений
    points = [
        (row["width"], row["height"])
        for row in report.image_sizes
        if row["width"] and row["height"]
    ]
    if points:
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.scatter([p[0] for p in points], [p[1] for p in points], s=14, alpha=0.7)
        ax.set_xlabel("Ширина")
        ax.set_ylabel("Высота")
        ax.set_title("Разрешения изображений")
        fig.tight_layout()
        path = out_dir / "image_sizes_scatter.png"
        fig.savefig(path, dpi=120)
        plt.close(fig)
        paths.append(str(path))

    return paths


def save_eda(report: DatasetReport, out_dir: str | Path = "artifacts/eda") -> Dict[str, List[str]]:
    """Сохраняет таблицы и (при наличии matplotlib) графики."""
    out_dir = Path(out_dir)
    tables = save_eda_tables(report, out_dir)
    plots = save_eda_plots(report, out_dir)
    return {"tables": tables, "plots": plots}
