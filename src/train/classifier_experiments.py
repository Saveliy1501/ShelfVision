"""Матрица экспериментов классификатора и сводный лидерборд."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .. import mlflow_utils
from ..config import (
    ClassifierDataConfig,
    ClassifierExperimentConfig,
    build_classifier_experiment,
)


def build_classifier_matrix(
    data: Optional[ClassifierDataConfig] = None,
    presets: Sequence[str] = (
        "convnext_tiny",
        "swin_t",
        "efficientnet_v2_s",
        "resnet50d",
    ),
    modes: Sequence[str] = ("full",),
    strategies: Sequence[str] = ("sampler",),
    selective_aug: bool = True,
    epochs: int = 25,
    seed: int = 42,
    overrides: Optional[Dict[str, Any]] = None,
) -> List[ClassifierExperimentConfig]:
    """Архитектуры × freeze-режимы × стратегии дисбаланса."""
    data = data or ClassifierDataConfig()
    configs: List[ClassifierExperimentConfig] = []
    for preset in presets:
        for mode in modes:
            for strategy in strategies:
                suffix = "" if selective_aug else "__noaug"
                name = f"{preset}__{mode}__{strategy}{suffix}"
                configs.append(
                    build_classifier_experiment(
                        preset,
                        mode,
                        data=data,
                        name=name,
                        imbalance_strategy=strategy,
                        selective_aug=selective_aug,
                        epochs=epochs,
                        seed=seed,
                        **(overrides or {}),
                    )
                )
    return configs


def build_imbalance_ablation(
    data: Optional[ClassifierDataConfig] = None,
    preset: str = "resnet18",
    epochs: int = 20,
    seed: int = 42,
    overrides: Optional[Dict[str, Any]] = None,
) -> List[ClassifierExperimentConfig]:
    """Абляция на быстром baseline: разные способы борьбы с дисбалансом.

    ``sampler_loss_noaug`` нужен, чтобы отдельно измерить вклад выборочной
    аугментации, а не только сэмплера/весов.
    """
    data = data or ClassifierDataConfig()
    variants = (
        ("baseline", "none", False),
        ("sampler", "sampler", True),
        ("loss", "loss", True),
        ("sampler_loss", "sampler_loss", True),
        ("sampler_loss_noaug", "sampler_loss", False),
    )
    configs: List[ClassifierExperimentConfig] = []
    for tag, strategy, selective in variants:
        configs.append(
            build_classifier_experiment(
                preset,
                "full",
                data=data,
                name=f"ablation__{preset}__{tag}",
                imbalance_strategy=strategy,
                selective_aug=selective,
                epochs=epochs,
                seed=seed,
                **(overrides or {}),
            )
        )
    return configs


def classifier_summary_row(
    name: str,
    summary: Dict[str, Any],
    cfg: ClassifierExperimentConfig,
) -> Dict[str, Any]:
    val = summary.get("val_metrics") or {}
    test = summary.get("test_metrics") or {}
    return {
        "name": name,
        "arch": cfg.model.arch,
        "freeze_mode": cfg.model.freeze_mode,
        "lr_mult": cfg.model.lr_mult,
        "backbone_lr_mult": cfg.model.backbone_lr_mult,
        "warmup_epochs": cfg.model.warmup_epochs,
        "amp": cfg.model.amp,
        "strategy": cfg.imbalance.strategy,
        "selective_aug": cfg.augment.selective,
        "image_size": cfg.model.image_size,
        "epochs": cfg.model.epochs,
        "batch": cfg.model.batch,
        "run_id": summary.get("run_id", ""),
        "save_dir": summary.get("save_dir", ""),
        "best_weights": summary.get("best_weights") or "",
        "best_epoch": summary.get("best_epoch", ""),
        "val_accuracy": val.get("accuracy", ""),
        "val_balanced_accuracy": val.get("balanced_accuracy", ""),
        "val_macro_f1": val.get("macro_f1", ""),
        "val_weighted_f1": val.get("weighted_f1", ""),
        "val_top3_accuracy": val.get("top3_accuracy", ""),
        "test_accuracy": test.get("accuracy", ""),
        "test_balanced_accuracy": test.get("balanced_accuracy", ""),
        "test_macro_f1": test.get("macro_f1", ""),
        "test_weighted_f1": test.get("weighted_f1", ""),
        "test_top3_accuracy": test.get("top3_accuracy", ""),
        "error": "",
    }


def _read_summary(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with open(path, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _write_summary(rows: Sequence[Dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def run_classifier_matrix(
    configs: Sequence[ClassifierExperimentConfig],
    experiment_name: str = "shelfvision-classifier",
    matrix_experiment: str = "shelfvision-classifier-matrix",
    tracking_dir: str | Path = "mlruns",
    summary_path: str | Path = "artifacts/classifier_matrix.csv",
    continue_on_error: bool = True,
    skip_existing: bool = True,
) -> List[Dict[str, Any]]:
    """Запускает матрицу, сохраняет/дополняет CSV и логирует сводку в MLflow."""
    from .classifier import train_classifier

    path = Path(summary_path)
    existing = _read_summary(path) if skip_existing else []

    def is_finished(row: Dict[str, Any], cfg: ClassifierExperimentConfig) -> bool:
        if _is_blank(row.get("best_weights")):
            return False
        if not _is_blank(row.get("error")):
            return False
        # Старые CSV без amp считаем amp=True; после перехода на amp=False
        # такие run'ы нужно переобучить, а не пропускать.
        row_amp = str(row.get("amp", "True")).strip().lower()
        if row_amp != str(cfg.model.amp).strip().lower():
            return False
        for field, expected in (
            ("image_size", cfg.model.image_size),
            ("batch", cfg.model.batch),
            ("epochs", cfg.model.epochs),
        ):
            value = row.get(field)
            if value not in (None, "") and str(value) != str(expected):
                return False
        return True

    finished = {
        str(row.get("name"))
        for row in existing
        if any(
            is_finished(row, cfg)
            for cfg in configs
            if str(row.get("name")) == cfg.name
        )
    }
    by_name = {str(row.get("name")): row for row in existing}

    for cfg in configs:
        if skip_existing and cfg.name in finished:
            print(f"[skip] {cfg.name}: уже обучен")
            continue
        print(f"\n=== {cfg.name} ===")
        try:
            summary = train_classifier(
                cfg,
                experiment_name=experiment_name,
                tracking_dir=tracking_dir,
                run_name=cfg.name,
            )
            by_name[cfg.name] = classifier_summary_row(cfg.name, summary, cfg)
        except Exception as exc:
            if not continue_on_error:
                raise
            message = str(exc)
            if "shared file mapping" in message or "1455" in message:
                message += (
                    " | Windows shared memory: set workers=0 "
                    "or increase the pagefile."
                )
            print(f"[error] {cfg.name}: {message}")
            row = classifier_summary_row(cfg.name, {}, cfg)
            row["error"] = message
            by_name[cfg.name] = row

        rows = [by_name[key] for key in sorted(by_name)]
        _write_summary(rows, path)

        # ????? ???????? ???????? ??????????? GPU ? host RAM.
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    rows = [by_name[key] for key in sorted(by_name)]
    path = _write_summary(rows, path)
    _log_matrix_summary(rows, path, matrix_experiment, tracking_dir)
    return rows


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip().lower() in {"", "nan", "none"}


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(number) else number


def classifier_quality_gate(
    row: Optional[Dict[str, Any]],
    min_macro_f1: float = 0.75,
    min_balanced_accuracy: float = 0.70,
) -> Dict[str, Any]:
    """Порог качества: оставлять модель или доразмечать данные."""
    if not row:
        return {
            "passed": False,
            "reason": "нет завершённого run",
            "min_macro_f1": min_macro_f1,
            "min_balanced_accuracy": min_balanced_accuracy,
        }
    macro_f1 = _as_float(row.get("test_macro_f1"))
    balanced = _as_float(row.get("test_balanced_accuracy"))
    passed = macro_f1 >= min_macro_f1 and balanced >= min_balanced_accuracy
    if passed:
        reason = "качество выше порога: модель можно оставить"
    else:
        reason = (
            "качество ниже порога: нужно доразметить слабые классы "
            "и переобучить"
        )
    return {
        "passed": passed,
        "reason": reason,
        "test_macro_f1": macro_f1,
        "test_balanced_accuracy": balanced,
        "min_macro_f1": min_macro_f1,
        "min_balanced_accuracy": min_balanced_accuracy,
    }


def plot_classifier_leaderboard(
    rows: Sequence[Dict[str, Any]],
    output_dir: str | Path = "artifacts/classifier_plots",
) -> Dict[str, str]:
    """Строит графики сравнения классификаторов и сохраняет их на диск."""
    completed = [
        row
        for row in rows
        if _is_blank(row.get("error")) and not _is_blank(row.get("best_weights"))
    ]
    if not completed:
        return {}

    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = [str(row.get("name", "")) for row in completed]
    val_macro = [_as_float(row.get("val_macro_f1")) for row in completed]
    test_macro = [_as_float(row.get("test_macro_f1")) for row in completed]
    val_acc = [_as_float(row.get("val_accuracy")) for row in completed]
    test_acc = [_as_float(row.get("test_accuracy")) for row in completed]
    balanced = [_as_float(row.get("test_balanced_accuracy")) for row in completed]

    paths: Dict[str, str] = {}

    order = sorted(range(len(completed)), key=lambda index: val_macro[index])
    fig, ax = plt.subplots(figsize=(12, max(4, 0.45 * len(completed))))
    ax.barh([names[index] for index in order], [val_macro[index] for index in order])
    ax.set_xlabel("val macro-F1")
    ax.set_title("Классификаторы: val macro-F1")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path = output_dir / "classifier_val_macro_f1.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths["val_macro_f1"] = str(path)

    order = sorted(range(len(completed)), key=lambda index: test_macro[index])
    fig, ax = plt.subplots(figsize=(12, max(4, 0.45 * len(completed))))
    ax.barh([names[index] for index in order], [test_macro[index] for index in order])
    ax.set_xlabel("test macro-F1")
    ax.set_title("Классификаторы: test macro-F1")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path = output_dir / "classifier_test_macro_f1.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths["test_macro_f1"] = str(path)

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.scatter(val_macro, test_macro, s=80)
    for index, name in enumerate(names):
        ax.annotate(name, (val_macro[index], test_macro[index]), fontsize=7)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel("val macro-F1")
    ax.set_ylabel("test macro-F1")
    ax.set_title("val vs test macro-F1")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = output_dir / "classifier_val_vs_test.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths["val_vs_test"] = str(path)

    fig, ax = plt.subplots(figsize=(10, max(4, 0.4 * len(completed))))
    x = range(len(completed))
    width = 0.38
    ax.bar([i - width / 2 for i in x], val_acc, width, label="val accuracy")
    ax.bar([i + width / 2 for i in x], test_acc, width, label="test accuracy")
    ax.plot(x, balanced, color="black", marker="o", label="test balanced accuracy")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names, rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.set_title("Accuracy и balanced accuracy")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = output_dir / "classifier_accuracy.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    paths["accuracy"] = str(path)

    return paths


def select_best_classifier(
    rows: Sequence[Dict[str, Any]],
    metric: str = "val_macro_f1",
) -> Optional[Dict[str, Any]]:
    """Выбирает лучший run по val macro-F1, затем balanced accuracy/accuracy."""
    clean = []
    for row in rows:
        if not _is_blank(row.get("error")):
            continue
        if _is_blank(row.get("best_weights")):
            continue
        value = row.get(metric)
        if value in (None, "", "nan"):
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isnan(numeric):
            continue
        clean.append(row)
    if not clean:
        return None
    return max(
        clean,
        key=lambda row: (
            float(row.get("val_macro_f1") or 0.0),
            float(row.get("val_balanced_accuracy") or 0.0),
            float(row.get("val_accuracy") or 0.0),
        ),
    )


def _log_matrix_summary(
    rows: Sequence[Dict[str, Any]],
    summary_path: Path,
    experiment_name: str,
    tracking_dir: str | Path,
) -> None:
    if not mlflow_utils.is_available():
        return
    mlflow = mlflow_utils._require_mlflow()
    mlflow_utils.setup_mlflow(
        tracking_dir=tracking_dir,
        experiment_name=experiment_name,
    )
    with mlflow.start_run(run_name="classifier-matrix-summary"):
        mlflow.log_dict({"rows": list(rows)}, "matrix_summary.json")
        if summary_path.exists():
            mlflow.log_artifact(str(summary_path))
        plot_dir = summary_path.parent / "classifier_plots"
        for path in plot_classifier_leaderboard(rows, plot_dir).values():
            if Path(path).exists():
                mlflow.log_artifact(path, artifact_path="plots")
        ok = sum(1 for row in rows if _is_blank(row.get("error")))
        mlflow_utils.log_metrics(
            {
                "matrix/experiments": float(len(rows)),
                "matrix/succeeded": float(ok),
                "matrix/failed": float(len(rows) - ok),
            }
        )
