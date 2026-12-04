"""Сбор и визуализация сравнения детекторных экспериментов."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

METRIC_COLUMNS = [
    "val_mAP50",
    "val_mAP50_95",
    "test_mAP50",
    "test_mAP50_95",
    "test_precision50",
    "test_recall50",
    "test_f150",
    "test_tp50",
    "test_fp50",
    "test_fn50",
    "count_mae",
    "count_rmse",
    "count_exact",
    "count_bias",
]

DISPLAY_COLUMNS = [
    "name",
    "family",
    "model",
    "mode",
    "epochs",
    "imgsz",
    "test_mAP50",
    "test_mAP50_95",
    "test_precision50",
    "test_recall50",
    "test_f150",
    "count_mae",
    "count_rmse",
    "count_exact",
    "count_bias",
]

_RENAME = {
    "detector": "model",
    "model_name": "model",
    "finetune": "mode",
    "freeze_mode": "mode",
    "val_mAP50-95": "val_mAP50_95",
    "test_mAP50-95": "test_mAP50_95",
}


def _first(row: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        value = row.get(key)
        if value is None:
            continue
        if isinstance(value, float) and np.isnan(value):
            continue
        if isinstance(value, str) and not value.strip():
            continue
        return value
    return None


def normalize_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Приводит сводки YOLO/RT-DETR/HF DETR к единому виду."""
    data = df.copy()
    for source, target in _RENAME.items():
        if source in data.columns and target not in data.columns:
            data = data.rename(columns={source: target})
    if "name" not in data:
        data["name"] = [f"run_{index}" for index in range(len(data))]
    if "family" not in data:
        data["family"] = ""
    if "model" not in data:
        data["model"] = data.get("model_name", data.get("detector", ""))
    else:
        for fallback in ("detector", "model_name"):
            if fallback in data:
                data["model"] = data["model"].fillna(data[fallback])
    if "mode" not in data:
        data["mode"] = data.get("finetune", data.get("freeze_mode", ""))
    else:
        for fallback in ("finetune", "freeze_mode"):
            if fallback in data:
                data["mode"] = data["mode"].fillna(data[fallback])
    if "error" not in data:
        data["error"] = ""
    if "best_weights" not in data:
        data["best_weights"] = ""

    family = data["family"].fillna("").astype(str)
    model = data["model"].fillna("").astype(str)
    data["family"] = np.where(
        family.str.len() > 0,
        family,
        np.where(model.str.contains("detr", case=False), "detr", "yolo"),
    )
    data["family"] = data["family"].replace({"hf_detr": "detr"})
    data["model"] = model.str.replace(r"^.*/", "", regex=True).replace("", "unknown")
    data["mode"] = (
        data["mode"]
        .fillna("")
        .astype(str)
        .replace({"": "full", "none": "full", "None": "full"})
    )
    data["label"] = data["name"].astype(str) + " [" + data["mode"] + "]"

    for column in METRIC_COLUMNS:
        if column not in data:
            data[column] = np.nan
        data[column] = pd.to_numeric(data[column], errors="coerce")
    for column in ("epochs", "batch", "imgsz"):
        if column not in data:
            data[column] = np.nan
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["error"] = data["error"].fillna("").astype(str)
    return data


def load_matrix_csvs(paths: Iterable[str | Path]) -> pd.DataFrame:
    frames: List[pd.DataFrame] = []
    for path in paths:
        path = Path(path)
        if not path.exists() or path.stat().st_size == 0:
            continue
        frame = pd.read_csv(path)
        frame["source_file"] = str(path)
        frames.append(frame)
    if not frames:
        return normalize_comparison(pd.DataFrame())
    return normalize_comparison(pd.concat(frames, ignore_index=True))


def load_comparison(
    paths: Iterable[str | Path],
    experiment_names: Sequence[str] = ("shelfvision-detector", "shelfvision-hf-detr"),
    tracking_dir: str | Path = "mlruns",
    use_mlflow_fallback: bool = True,
    include_mlflow: bool = False,
) -> pd.DataFrame:
    """Загружает CSV-сводки; при include_mlflow добавляет завершённые run'ы MLflow."""
    path_list = [Path(path) for path in paths]
    frames: List[pd.DataFrame] = []
    for path in path_list:
        if path.exists() and path.stat().st_size > 0:
            frame = normalize_comparison(pd.read_csv(path))
            frame["source_file"] = str(path)
            frames.append(frame)
    if include_mlflow:
        mlflow_frame = collect_mlflow_runs(
            experiment_names=experiment_names,
            tracking_dir=tracking_dir,
        )
        frames = [mlflow_frame, *frames]
        if frames:
            combined = normalize_comparison(pd.concat(frames, ignore_index=True))
            combined["_ok"] = (
                combined["error"].fillna("").eq("")
                & combined["test_mAP50_95"].notna()
            ).astype(int)
            combined = (
                combined.sort_values("_ok", kind="mergesort")
                .drop_duplicates("name", keep="last")
                .drop(columns=["_ok"])
            )
            return normalize_comparison(combined)
    if frames:
        return normalize_comparison(pd.concat(frames, ignore_index=True))
    if use_mlflow_fallback:
        return collect_mlflow_runs(experiment_names=experiment_names, tracking_dir=tracking_dir)
    return normalize_comparison(pd.DataFrame())


def collect_mlflow_runs(
    experiment_names: Sequence[str] = ("shelfvision-detector", "shelfvision-hf-detr"),
    tracking_dir: str | Path = "mlruns",
) -> pd.DataFrame:
    """Достаёт завершённые и упавшие run'ы из MLflow в единую таблицу."""
    from . import mlflow_utils

    mlflow = mlflow_utils._require_mlflow()
    mlflow.set_tracking_uri(mlflow_utils.resolve_tracking_uri(tracking_dir))
    existing_names = [
        name
        for name in experiment_names
        if mlflow.get_experiment_by_name(name) is not None
    ]
    if not existing_names:
        return normalize_comparison(pd.DataFrame())
    runs = mlflow.search_runs(
        experiment_names=existing_names,
        order_by=["start_time ASC"],
        output_format="pandas",
    )
    rows: List[Dict[str, Any]] = []
    for _, row in runs.iterrows():
        name = str(_first(row, "tags.mlflow.runName") or "")
        if name in {"matrix-summary", ""}:
            continue
        family = _first(row, "tags.detector.family", "params.detector.family")
        model = _first(
            row,
            "params.detector.model",
            "params.model.model_name",
            "tags.detector.model",
        )
        mode = _first(
            row,
            "params.detector.freeze_mode",
            "params.model.freeze_strategy",
            "tags.detector.freeze_mode",
        )
        if str(_first(row, "params.model.lora") or "").lower() == "true":
            mode = "lora"
        elif str(mode or "").strip().lower() in {"", "none"}:
            mode = "full"
        status = str(_first(row, "status") or "")
        best_weights = ""
        counting_csv = ""
        artifact_uri = _first(row, "artifact_uri")
        if artifact_uri:
            from urllib.parse import unquote, urlparse

            parsed = urlparse(str(artifact_uri))
            if parsed.scheme == "file":
                artifact_dir = Path(unquote(parsed.path.lstrip("/")))
                candidate = artifact_dir / "weights" / "best.pt"
                if candidate.exists():
                    best_weights = str(candidate)
                for candidate_name in (
                    "counting_test.csv",
                    "counting_test.json",
                    "final_test.json",
                ):
                    candidate_counting = artifact_dir / candidate_name
                    if candidate_counting.exists():
                        counting_csv = str(candidate_counting)
                        break
        rows.append(
            {
                "name": name,
                "family": family or "",
                "model": model or "",
                "mode": mode or "",
                "epochs": _first(row, "params.detector.epochs", "params.model.epochs"),
                "batch": _first(row, "params.detector.batch", "params.model.batch"),
                "imgsz": _first(row, "params.detector.imgsz", "params.model.imgsz"),
                "run_id": _first(row, "run_id"),
                "best_weights": best_weights,
                "counting_csv": counting_csv,
                "val_mAP50": _first(
                    row, "metrics.final_val/mAP50", "metrics.hf/val_mAP50"
                ),
                "val_mAP50-95": _first(
                    row, "metrics.final_val/mAP50-95", "metrics.best_mAP50-95"
                ),
                "test_mAP50": _first(row, "metrics.final_test/mAP50"),
                "test_mAP50-95": _first(row, "metrics.final_test/mAP50-95"),
                "test_precision50": _first(
                    row,
                    "metrics.final_test/precision50",
                    "metrics.final_test/precision",
                ),
                "test_recall50": _first(
                    row,
                    "metrics.final_test/recall50",
                    "metrics.final_test/recall",
                ),
                "test_f150": _first(
                    row,
                    "metrics.final_test/f150",
                    "metrics.final_test/f1",
                ),
                "test_tp50": _first(row, "metrics.final_test/tp50"),
                "test_fp50": _first(row, "metrics.final_test/fp50"),
                "test_fn50": _first(row, "metrics.final_test/fn50"),
                "count_mae": _first(
                    row, "metrics.final_test/count_mae", "metrics.counting/mae"
                ),
                "count_rmse": _first(
                    row, "metrics.final_test/count_rmse", "metrics.counting/rmse"
                ),
                "count_exact": _first(
                    row, "metrics.final_test/count_exact", "metrics.counting/exact_match"
                ),
                "count_bias": _first(
                    row, "metrics.final_test/count_bias", "metrics.counting/bias"
                ),
                "error": "" if status == "FINISHED" else status,
            }
        )
    return normalize_comparison(pd.DataFrame(rows))


def select_best(df: pd.DataFrame) -> Optional[pd.Series]:
    """Выбирает чемпиона по критерию «правильное количество верных боксов».

    Приоритет: минимальный count_mae, затем максимальный count_exact,
    затем максимальный recall@0.5 (боксы не теряются), затем f1@0.5.
    """
    data = normalize_comparison(df)
    data = data.loc[
        data["error"].fillna("").eq("")
        & data["count_mae"].notna()
        & data["best_weights"].fillna("").astype(str).ne("")
    ].copy()
    if data.empty:
        return None
    data["_exact"] = pd.to_numeric(data["count_exact"], errors="coerce")
    data["_recall"] = pd.to_numeric(data["test_recall50"], errors="coerce")
    data["_f1"] = pd.to_numeric(data["test_f150"], errors="coerce")
    data["_mae"] = pd.to_numeric(data["count_mae"], errors="coerce")
    data = data.sort_values(
        ["_mae", "_exact", "_recall", "_f1"],
        ascending=[True, False, False, False],
        na_position="last",
        kind="mergesort",
    )
    return data.drop(columns=["_mae", "_exact", "_recall", "_f1"]).iloc[0]


def comparison_table(df: pd.DataFrame) -> pd.DataFrame:
    data = normalize_comparison(df)
    columns = [column for column in DISPLAY_COLUMNS if column in data]
    table = data.loc[data["error"].fillna("").eq(""), columns].copy()
    sort_columns = [
        column
        for column in ("count_mae", "count_exact", "test_recall50", "test_f150")
        if column in table
    ]
    if sort_columns:
        ascending = [
            column == "count_mae" for column in sort_columns
        ]
        table = table.sort_values(
            sort_columns,
            ascending=ascending,
            na_position="last",
            kind="mergesort",
        )
    for column in METRIC_COLUMNS:
        if column in table:
            table[column] = table[column].round(4)
    return table.reset_index(drop=True)


def _plot_path(path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_metric_bars(
    df: pd.DataFrame,
    metric: str,
    path: str | Path,
    title: Optional[str] = None,
) -> Optional[Path]:
    import matplotlib.pyplot as plt

    data = normalize_comparison(df).dropna(subset=[metric])
    data = data.loc[data["error"].fillna("").eq("")]
    if data.empty:
        return None
    data = data.sort_values(metric)
    fig, ax = plt.subplots(figsize=(10, max(3, 0.45 * len(data))))
    ax.barh(data["label"], data[metric], color="#2a6f97")
    for index, value in enumerate(data[metric]):
        ax.text(value, index, f" {value:.4f}", va="center", fontsize=8)
    ax.set_xlabel(metric)
    ax.set_title(title or metric)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    out = _plot_path(path)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_metric_scatter(
    df: pd.DataFrame,
    x: str = "test_mAP50_95",
    y: str = "count_mae",
    path: str | Path = "artifacts/comparison/scatter.png",
) -> Optional[Path]:
    import matplotlib.pyplot as plt

    data = normalize_comparison(df).dropna(subset=[x, y])
    data = data.loc[data["error"].fillna("").eq("")]
    if data.empty:
        return None
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(data[x], data[y], s=70, color="#c1121f")
    for _, row in data.iterrows():
        ax.annotate(str(row["name"]), (row[x], row[y]), fontsize=7, alpha=0.8)
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    ax.set_title(f"{x} vs {y}")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out = _plot_path(path)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_training_curves(
    results: Mapping[str, str | Path],
    path: str | Path = "artifacts/comparison/training_curves.png",
    metric_candidates: Sequence[str] = (
        "metrics/mAP50-95(B)",
        "metrics/mAP50-95",
        "val_mAP50-95",
    ),
) -> Optional[Path]:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5))
    plotted = False
    for label, csv_path in results.items():
        path_obj = Path(csv_path)
        if not path_obj.exists():
            continue
        frame = pd.read_csv(path_obj)
        column = next(
            (candidate for candidate in metric_candidates if candidate in frame), None
        )
        if column is None or "epoch" not in frame:
            continue
        ax.plot(frame["epoch"], frame[column], label=str(label), linewidth=1.8)
        plotted = True
    if not plotted:
        plt.close(fig)
        return None
    ax.set_xlabel("epoch")
    ax.set_ylabel("mAP50-95")
    ax.set_title("Training curves")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    out = _plot_path(path)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def _load_counting_frame(path: str | Path) -> pd.DataFrame:
    candidate_path = Path(path)
    if not candidate_path.exists():
        for alt in ("counting_test.csv", "counting_test.json", "final_test.json"):
            alt_path = candidate_path.parent / alt
            if alt_path.exists():
                candidate_path = alt_path
                break
    if candidate_path.suffix.lower() == ".json":
        payload = json.loads(candidate_path.read_text(encoding="utf-8"))
        rows = payload.get("per_image")
        if rows is None and isinstance(payload.get("counting"), dict):
            rows = payload["counting"].get("per_image")
        return pd.DataFrame(rows or [])
    return pd.read_csv(candidate_path)


def worst_counting_images(
    counting_csv: str | Path,
    limit: int = 10,
) -> pd.DataFrame:
    """Изображения с наибольшей ошибкой подсчёта (|pred - gt|)."""
    counting = _load_counting_frame(counting_csv)
    if counting.empty:
        return counting
    counting = counting.copy()
    counting["abs_diff"] = pd.to_numeric(counting["diff"], errors="coerce").abs()
    return (
        counting.sort_values(["abs_diff", "image"], ascending=[False, True])
        .head(max(0, int(limit)))
        .reset_index(drop=True)
    )


def save_comparison(
    df: pd.DataFrame,
    out_dir: str | Path = "artifacts/comparison",
) -> Dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    data = normalize_comparison(df)
    table = comparison_table(data)
    csv_path = out / "summary.csv"
    table.to_csv(csv_path, index=False)
    json_path = out / "summary.json"
    json_path.write_text(
        table.to_json(orient="records", force_ascii=False, indent=2),
        encoding="utf-8",
    )
    plots = {
        "mAP50": plot_metric_bars(
            data, "test_mAP50", out / "test_mAP50.png", "Test mAP50"
        ),
        "count_mae": plot_metric_bars(
            data, "count_mae", out / "count_mae.png", "Counting MAE (lower is better)"
        ),
        "count_exact": plot_metric_bars(
            data,
            "count_exact",
            out / "count_exact.png",
            "Counting exact match (higher is better)",
        ),
        "recall50": plot_metric_bars(
            data,
            "test_recall50",
            out / "test_recall50.png",
            "Test recall@IoU0.5 (higher is better)",
        ),
        "scatter": plot_metric_scatter(data, path=out / "map_vs_mae.png"),
    }
    return {
        "table": table,
        "csv": csv_path,
        "json": json_path,
        "plots": {key: value for key, value in plots.items() if value is not None},
    }
