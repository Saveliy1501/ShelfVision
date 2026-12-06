"""Обучение классификатора брендов с компенсацией дисбаланса классов.

Ключевые идеи:
* ``WeightedRandomSampler`` и/или взвешенный CrossEntropy;
* выборочная (selective) аугментация только для миноритарных классов;
* честная валидация: аугментации только в train, val/test — resize + normalize;
* MLflow: конфиг, версия датасета, метрики по эпохам, per-class отчёт,
  confusion matrix, превью и ``best.pt``.
"""
from __future__ import annotations

import csv
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    top_k_accuracy_score,
)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.models import get_model
from torchvision.transforms import InterpolationMode

from .. import mlflow_utils
from ..config import (
    CLASSIFIER_FREEZE_MODES,
    PROJECT_ROOT,
    ClassifierExperimentConfig,
    resolve_path,
)
from ..dataset.classification import (
    ClassificationDatasetReport,
    ClassificationRecord,
    class_counts,
    class_weights,
    log_classification_dataset_to_active_run,
    minority_class_names,
    scan_classification_dataset,
)
from ..eval.detection import safe_metric_key

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ClassificationDataset(Dataset):
    """Возвращает (image, label); для minority-классов применяет strong_aug."""

    def __init__(
        self,
        records: Sequence[ClassificationRecord],
        transform: Any,
        strong_transform: Optional[Any] = None,
        strong_labels: Optional[Sequence[int]] = None,
    ) -> None:
        self.records = list(records)
        self.transform = transform
        self.strong_transform = strong_transform
        self.strong_labels = set(strong_labels or [])

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        record = self.records[index]
        with Image.open(record.path) as image:
            image = image.convert("RGB")
        transform = (
            self.strong_transform
            if self.strong_transform is not None and record.label in self.strong_labels
            else self.transform
        )
        return transform(image), record.label


def build_transforms(cfg: ClassifierExperimentConfig):
    """Возвращает base_train, strong_train и eval-трансформации."""
    size = int(cfg.model.image_size)
    aug = cfg.augment
    base_train = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                size,
                scale=tuple(aug.base_scale),
                ratio=(0.85, 1.15),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomRotation(aug.rotation),
            transforms.ColorJitter(
                brightness=aug.color_jitter,
                contrast=aug.color_jitter,
                saturation=aug.color_jitter,
                hue=min(aug.color_jitter / 4.0, 0.1),
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=aug.random_erasing, value="random"),
        ]
    )
    strong_train = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                size,
                scale=tuple(aug.strong_scale),
                ratio=(0.75, 1.33),
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.RandomRotation(aug.strong_rotation),
            transforms.ColorJitter(
                brightness=aug.strong_color_jitter,
                contrast=aug.strong_color_jitter,
                saturation=aug.strong_color_jitter,
                hue=min(aug.strong_color_jitter / 4.0, 0.15),
            ),
            transforms.RandomGrayscale(p=0.10),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=aug.strong_random_erasing, value="random"),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize(
                size + 32, interpolation=InterpolationMode.BICUBIC
            ),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    return base_train, strong_train, eval_transform


def _replace_head(model: nn.Module, arch: str, num_classes: int) -> None:
    if arch.startswith("resnet") and isinstance(getattr(model, "fc", None), nn.Linear):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return

    if arch.startswith("swin") and isinstance(getattr(model, "head", None), nn.Linear):
        model.head = nn.Linear(model.head.in_features, num_classes)
        return

    classifier = getattr(model, "classifier", None)
    if isinstance(classifier, nn.Linear):
        model.classifier = nn.Linear(classifier.in_features, num_classes)
        return
    if isinstance(classifier, nn.Sequential):
        for index in reversed(range(len(classifier))):
            layer = classifier[index]
            if isinstance(layer, nn.Linear):
                classifier[index] = nn.Linear(layer.in_features, num_classes)
                return
    raise ValueError(f"Не умею заменять голову для архитектуры '{arch}'")


def _head_prefix(arch: str) -> str:
    if arch.startswith("resnet"):
        return "fc"
    if arch.startswith("swin"):
        return "head"
    return "classifier"


def _partial_prefixes(model: nn.Module, arch: str) -> List[str]:
    prefixes = [_head_prefix(arch)]
    if arch.startswith("resnet"):
        prefixes.append("layer4")
    elif arch.startswith(("efficientnet", "convnext", "swin")) and hasattr(
        model, "features"
    ):
        count = len(model.features)
        prefixes.extend(f"features.{index}" for index in range(max(0, count - 2), count))
    return prefixes


def _apply_freeze(model: nn.Module, arch: str, freeze_mode: str) -> None:
    if freeze_mode not in CLASSIFIER_FREEZE_MODES:
        raise ValueError(f"Неизвестный freeze_mode: {freeze_mode}")
    for parameter in model.parameters():
        parameter.requires_grad = False
    if freeze_mode == "full":
        for parameter in model.parameters():
            parameter.requires_grad = True
        return
    prefixes = _partial_prefixes(model, arch) if freeze_mode == "partial" else [_head_prefix(arch)]
    for name, parameter in model.named_parameters():
        if any(name == prefix or name.startswith(f"{prefix}.") for prefix in prefixes):
            parameter.requires_grad = True


def build_model(
    arch: str,
    num_classes: int,
    pretrained: bool = True,
    freeze_mode: str = "full",
) -> nn.Module:
    if arch == "resnet50d":
        try:
            import timm
        except ImportError as exc:  # pragma: no cover - зависит от окружения
            raise ImportError(
                "Для resnet50d нужен timm. Установите: pip install timm"
            ) from exc
        model = timm.create_model(
            "resnet50d",
            pretrained=pretrained,
            num_classes=num_classes,
        )
        _apply_freeze(model, arch, freeze_mode)
        return model

    try:
        model = get_model(arch, weights="DEFAULT" if pretrained else None)
    except TypeError:
        model = get_model(arch, pretrained=pretrained)
    _replace_head(model, arch, num_classes)
    _apply_freeze(model, arch, freeze_mode)
    return model


def _make_sampler(
    records: Sequence[ClassificationRecord],
    strategy: str,
    power: float,
) -> Optional[WeightedRandomSampler]:
    if "sampler" not in strategy:
        return None
    counts = Counter(record.class_name for record in records)
    weights = [1.0 / (counts[record.class_name] ** max(power, 1e-6)) for record in records]
    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(records),
        replacement=True,
    )


def _make_loss_weights(
    records: Sequence[ClassificationRecord],
    class_names: Sequence[str],
    cfg: ClassifierExperimentConfig,
) -> Optional[torch.Tensor]:
    if "loss" not in cfg.imbalance.strategy:
        return None
    counts = class_counts(records, split="train")
    weights = class_weights(
        counts,
        weighting=cfg.imbalance.loss_weighting,
        beta=cfg.imbalance.beta,
    )
    return torch.tensor(
        [weights.get(name, 1.0) for name in class_names], dtype=torch.float32
    )


def _make_loaders(
    records: Sequence[ClassificationRecord],
    class_names: Sequence[str],
    cfg: ClassifierExperimentConfig,
    eval_transform: Any,
):
    train_records = [record for record in records if record.split == "train"]
    val_records = [record for record in records if record.split == "val"]
    test_records = [record for record in records if record.split == "test"]
    if not train_records:
        raise ValueError("В train нет изображений")
    if not val_records:
        raise ValueError("В val нет изображений")

    base_train, strong_train, _ = build_transforms(cfg)
    strong_names = (
        minority_class_names(train_records, cfg.augment.strong_quantile)
        if cfg.augment.selective
        else []
    )
    name_to_label = {name: index for index, name in enumerate(class_names)}
    strong_labels = [name_to_label[name] for name in strong_names if name in name_to_label]

    train_dataset = ClassificationDataset(
        train_records,
        base_train,
        strong_train if cfg.augment.selective else None,
        strong_labels,
    )
    val_dataset = ClassificationDataset(val_records, eval_transform)
    test_dataset = ClassificationDataset(test_records, eval_transform)
    sampler = _make_sampler(
        train_records,
        cfg.imbalance.strategy,
        cfg.imbalance.sampler_power,
    )

    workers = int(cfg.model.workers)
    # Воркеры оставляем только для train. На Windows несколько persistent
    # DataLoader'ов (train/val/test) могут зависнуть на shared memory.
    train_common = dict(
        batch_size=int(cfg.model.batch),
        num_workers=workers,
        pin_memory=False,
    )
    if workers > 0:
        train_common["persistent_workers"] = True
        train_common["prefetch_factor"] = 2
    eval_common = dict(
        batch_size=int(cfg.model.batch),
        num_workers=0,
        pin_memory=False,
    )
    train_loader = DataLoader(
        train_dataset,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=False,
        **train_common,
    )
    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        sampler=None,
        drop_last=False,
        **eval_common,
    )
    test_loader = (
        DataLoader(
            test_dataset,
            shuffle=False,
            sampler=None,
            drop_last=False,
            **eval_common,
        )
        if test_records
        else None
    )
    return (
        train_loader,
        val_loader,
        test_loader,
        train_records,
        val_records,
        test_records,
        strong_names,
    )


def _make_optimizer(
    model: nn.Module,
    cfg: ClassifierExperimentConfig,
) -> torch.optim.Optimizer:
    head_prefix = _head_prefix(cfg.model.arch)
    head_params = []
    backbone_params = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name == head_prefix or name.startswith(f"{head_prefix}."):
            head_params.append(parameter)
        else:
            backbone_params.append(parameter)

    head_lr = cfg.model.lr * cfg.model.lr_mult
    backbone_lr = cfg.model.lr * cfg.model.backbone_lr_mult
    groups = []
    if backbone_params and backbone_lr > 0:
        groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        groups.append({"params": head_params, "lr": head_lr})
    if not groups:
        groups.append(
            {
                "params": [p for p in model.parameters() if p.requires_grad],
                "lr": head_lr,
            }
        )
    return torch.optim.AdamW(
        groups,
        weight_decay=cfg.model.weight_decay,
    )


def _metrics_from_predictions(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    probabilities: np.ndarray,
    loss: float,
    class_names: Sequence[str],
) -> Tuple[Dict[str, float], Dict[str, Any], np.ndarray]:
    labels = list(range(len(class_names)))
    metrics = {
        "loss": float(loss),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)
        ),
    }
    if len(class_names) >= 3 and len(y_true) > 0:
        try:
            metrics["top3_accuracy"] = float(
                top_k_accuracy_score(
                    y_true,
                    probabilities,
                    k=3,
                    labels=labels,
                )
            )
        except Exception:
            pass
    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return metrics, report, matrix


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    amp: bool,
    scaler: Optional[Any],
) -> Tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.amp.autocast("cuda", enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            if not torch.isfinite(loss).all():
                raise FloatingPointError(
                    "Non-finite loss. Отключите AMP (amp=False), уменьшите lr "
                    "или проверьте данные."
                )
            if training:
                if scaler is not None and amp:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
        total_loss += float(loss.detach().item()) * labels.size(0)
        total_correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += int(labels.size(0))
    return total_loss / max(total, 1), total_correct / max(total, 1)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_names: Sequence[str],
    amp: bool = False,
) -> Tuple[
    Dict[str, float],
    Dict[str, Any],
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    y_true: List[int] = []
    y_pred: List[int] = []
    probabilities: List[np.ndarray] = []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=amp):
                logits = model(images)
                loss = criterion(logits, labels)
            probs = torch.softmax(logits, dim=1)
            total_loss += float(loss.item()) * labels.size(0)
            total += int(labels.size(0))
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())
            probabilities.append(probs.cpu().numpy())
    all_probs = np.concatenate(probabilities, axis=0) if probabilities else np.zeros((0, len(class_names)))
    metrics, report, matrix = _metrics_from_predictions(
        y_true,
        y_pred,
        all_probs,
        total_loss / max(total, 1),
        class_names,
    )
    return metrics, report, matrix, np.asarray(y_true), np.asarray(y_pred), all_probs


def _save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )


def _save_report_csv(report: Dict[str, Any], class_names: Sequence[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "precision", "recall", "f1-score", "support"])
        for class_name in class_names:
            row = report.get(class_name) or {}
            writer.writerow(
                [
                    class_name,
                    row.get("precision", 0.0),
                    row.get("recall", 0.0),
                    row.get("f1-score", 0.0),
                    row.get("support", 0),
                ]
            )
        for key in ("macro avg", "weighted avg"):
            row = report.get(key) or {}
            writer.writerow(
                [
                    key,
                    row.get("precision", 0.0),
                    row.get("recall", 0.0),
                    row.get("f1-score", 0.0),
                    row.get("support", 0),
                ]
            )


def _save_confusion_matrix(
    matrix: np.ndarray,
    class_names: Sequence[str],
    path: Path,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    size = max(8.0, len(class_names) * 0.75)
    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=list(class_names),
        yticklabels=list(class_names),
        ylabel="Истинный класс",
        xlabel="Предсказанный класс",
        title="Confusion matrix",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                str(int(matrix[row, column])),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > matrix.max() / 2 else "black",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_history(history: Sequence[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def _save_history_plot(history: Sequence[Dict[str, Any]], path: Path) -> None:
    if not history:
        return
    epochs = [int(row["epoch"]) for row in history]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].set_title("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(epochs, [row["train_accuracy"] for row in history], label="train accuracy")
    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="val accuracy")
    axes[1].plot(
        epochs,
        [row["val_macro_f1"] for row in history],
        label="val macro-F1",
    )
    axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Accuracy / macro-F1")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_preview(
    model: nn.Module,
    records: Sequence[ClassificationRecord],
    class_names: Sequence[str],
    eval_transform: Any,
    device: torch.device,
    path: Path,
    limit: int = 8,
) -> None:
    if not records:
        return
    model.eval()
    sample = list(records[: max(0, limit)])
    columns = 4
    rows = max(1, (len(sample) + columns - 1) // columns)
    fig, axes = plt.subplots(rows, columns, figsize=(columns * 3.2, rows * 3.2))
    axes = np.asarray(axes).reshape(-1)
    for axis in axes:
        axis.axis("off")
    with torch.no_grad():
        for index, record in enumerate(sample):
            with Image.open(record.path) as image:
                image = image.convert("RGB")
            tensor = eval_transform(image).unsqueeze(0).to(device)
            logits = model(tensor)
            predicted = int(logits.argmax(dim=1).item())
            axis = axes[index]
            axis.imshow(image)
            axis.axis("off")
            color = "green" if predicted == record.label else "red"
            axis.set_title(
                f"GT: {record.class_name}\nPred: {class_names[predicted]}",
                fontsize=8,
                color=color,
            )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _checkpoint_payload(
    model: nn.Module,
    cfg: ClassifierExperimentConfig,
    class_names: Sequence[str],
    metrics: Dict[str, float],
) -> Dict[str, Any]:
    return {
        "arch": cfg.model.arch,
        "state_dict": model.state_dict(),
        "class_names": list(class_names),
        "image_size": int(cfg.model.image_size),
        "metrics": metrics,
        "config": cfg.to_dict(),
    }


def train_classifier(
    cfg: ClassifierExperimentConfig,
    experiment_name: str = "shelfvision-classifier",
    tracking_dir: str | Path = "mlruns",
    tracking_uri: Optional[str] = None,
    run_name: Optional[str] = None,
    log_dataset: bool = True,
    log_manifest: bool = False,
    eval_test: bool = True,
) -> Dict[str, Any]:
    """Обучает один классификатор и возвращает сводку."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cudnn.benchmark = True

    records, report = scan_classification_dataset(cfg.data)
    class_names = list(report.class_names)
    base_train, strong_train, eval_transform = build_transforms(cfg)
    (
        train_loader,
        val_loader,
        test_loader,
        train_records,
        val_records,
        test_records,
        strong_names,
    ) = _make_loaders(records, class_names, cfg, eval_transform)

    device = torch.device(
        cfg.model.device if torch.cuda.is_available() else "cpu"
    )
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    amp = bool(cfg.model.amp and device.type == "cuda")
    model = build_model(
        cfg.model.arch,
        len(class_names),
        pretrained=cfg.model.pretrained,
        freeze_mode=cfg.model.freeze_mode,
    )
    if cfg.model.init_weights:
        init_path = resolve_path(cfg.model.init_weights)
        if init_path.exists():
            checkpoint = torch.load(init_path, map_location="cpu")
            state = checkpoint.get("state_dict", checkpoint)
            model.load_state_dict(state, strict=False)
            print(f"init classifier weights: {init_path}")
    model = model.to(device)
    optimizer = _make_optimizer(model, cfg)
    epochs = max(1, int(cfg.model.epochs))
    warmup = max(0, int(cfg.model.warmup_epochs))
    if warmup > 0 and epochs > warmup:
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                torch.optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=0.1,
                    total_iters=warmup,
                ),
                torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=max(1, epochs - warmup),
                ),
            ],
            milestones=[warmup],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=epochs,
        )
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    loss_weights = _make_loss_weights(records, class_names, cfg)
    if loss_weights is not None:
        loss_weights = loss_weights.to(device)
    criterion = nn.CrossEntropyLoss(
        weight=loss_weights,
        label_smoothing=float(cfg.model.label_smoothing),
    )

    save_dir = resolve_path(cfg.model.project) / cfg.name
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "best.pt"
    last_path = save_dir / "last.pt"
    history: List[Dict[str, Any]] = []
    best_macro_f1 = -1.0
    best_epoch = 0
    stale_epochs = 0
    train_counts = class_counts(train_records, split="train")
    weights_map = class_weights(
        train_counts,
        weighting=cfg.imbalance.loss_weighting,
        beta=cfg.imbalance.beta,
    )

    mlflow = mlflow_utils._require_mlflow()
    with mlflow_utils.start_run(
        cfg,
        run_name=run_name or cfg.name,
        tracking_dir=tracking_dir,
        tracking_uri=tracking_uri,
        experiment_name=experiment_name,
        extra_tags={
            "classifier.arch": cfg.model.arch,
            "classifier.freeze_mode": cfg.model.freeze_mode,
            "classifier.imbalance": cfg.imbalance.strategy,
            "classifier.selective_aug": str(cfg.augment.selective),
            "classifier.init_weights": cfg.model.init_weights or "",
        },
    ) as run:
        if log_dataset:
            log_classification_dataset_to_active_run(
                cfg.data,
                records,
                report,
                log_manifest=log_manifest,
            )
        mlflow.log_dict({"class_names": class_names}, "class_names.json")
        mlflow.log_dict(train_counts, "class_counts.json")
        mlflow.log_dict(weights_map, "class_weights.json")
        mlflow.log_dict(
            {"strong_classes": strong_names, "quantile": cfg.augment.strong_quantile},
            "augmentation/selective.json",
        )

        for epoch in range(1, int(cfg.model.epochs) + 1):
            train_start = time.perf_counter()
            train_loss, train_accuracy = _run_epoch(
                model,
                train_loader,
                criterion,
                optimizer,
                device,
                amp,
                scaler,
            )
            train_time = time.perf_counter() - train_start
            val_start = time.perf_counter()
            val_metrics, _, _, _, _, _ = evaluate(
                model,
                val_loader,
                device,
                class_names,
                amp=amp,
            )
            val_time = time.perf_counter() - val_start
            scheduler.step()
            learning_rate = max(float(group["lr"]) for group in optimizer.param_groups)
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "val_loss": val_metrics["loss"],
                "val_accuracy": val_metrics["accuracy"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
                "train_time": train_time,
                "val_time": val_time,
                "lr": learning_rate,
            }
            history.append(row)
            mlflow_utils.log_metrics(
                {
                    "epoch/train_loss": train_loss,
                    "epoch/train_accuracy": train_accuracy,
                    "epoch/val_loss": val_metrics["loss"],
                    "epoch/val_accuracy": val_metrics["accuracy"],
                    "epoch/val_balanced_accuracy": val_metrics["balanced_accuracy"],
                    "epoch/val_macro_f1": val_metrics["macro_f1"],
                    "epoch/train_time": train_time,
                    "epoch/val_time": val_time,
                    "epoch/lr": learning_rate,
                },
                step=epoch,
            )
            print(
                f"epoch {epoch:02d}/{cfg.model.epochs} "
                f"train_loss={train_loss:.4f} train_acc={train_accuracy:.4f} "
                f"val_macro_f1={val_metrics['macro_f1']:.4f} "
                f"train={train_time:.1f}s val={val_time:.1f}s"
            )

            if val_metrics["macro_f1"] > best_macro_f1 + 1e-6:
                best_macro_f1 = val_metrics["macro_f1"]
                best_epoch = epoch
                stale_epochs = 0
                torch.save(
                    _checkpoint_payload(model, cfg, class_names, val_metrics),
                    best_path,
                )
            else:
                stale_epochs += 1
            if stale_epochs >= int(cfg.model.patience):
                print(f"early stopping: нет улучшения {stale_epochs} эпох")
                break

        torch.save(
            _checkpoint_payload(model, cfg, class_names, {"val_macro_f1": best_macro_f1}),
            last_path,
        )
        if best_path.exists():
            checkpoint = torch.load(best_path, map_location=device)
            model.load_state_dict(checkpoint["state_dict"])
        model.eval()

        val_metrics, val_report, val_matrix, _, _, _ = evaluate(
            model,
            val_loader,
            device,
            class_names,
            amp=amp,
        )
        test_metrics: Dict[str, float] = {}
        test_report: Dict[str, Any] = {}
        if eval_test and test_loader is not None:
            test_metrics, test_report, test_matrix, _, _, _ = evaluate(
                model,
                test_loader,
                device,
                class_names,
                amp=amp,
            )
            mlflow_utils.log_metrics(
                {f"final_test/{key}": value for key, value in test_metrics.items()}
            )
            _save_confusion_matrix(
                test_matrix,
                class_names,
                save_dir / "confusion_matrix_test.png",
            )
            _save_report_csv(
                test_report,
                class_names,
                save_dir / "classification_report_test.csv",
            )
            for class_name in class_names:
                row = test_report.get(class_name) or {}
                safe = safe_metric_key(class_name)
                mlflow_utils.log_metrics(
                    {
                        f"class/{safe}/precision": row.get("precision", 0.0),
                        f"class/{safe}/recall": row.get("recall", 0.0),
                        f"class/{safe}/f1": row.get("f1-score", 0.0),
                    }
                )

        mlflow_utils.log_metrics(
            {f"final_val/{key}": value for key, value in val_metrics.items()}
        )
        _save_confusion_matrix(
            val_matrix,
            class_names,
            save_dir / "confusion_matrix_val.png",
        )
        _save_report_csv(
            val_report,
            class_names,
            save_dir / "classification_report_val.csv",
        )
        _save_history(history, save_dir / "history.csv")
        _save_history_plot(history, save_dir / "history.png")
        _save_json(
            {
                "val": val_metrics,
                "test": test_metrics,
                "val_report": val_report,
                "test_report": test_report,
                "class_counts": report.counts,
                "class_weights": weights_map,
                "strong_classes": strong_names,
                "best_epoch": best_epoch,
            },
            save_dir / "metrics.json",
        )
        _save_preview(
            model,
            val_records,
            class_names,
            eval_transform,
            device,
            save_dir / "preview_val.png",
            limit=int(cfg.model.preview_images),
        )

        for filename in (
            "class_names.json",
            "class_counts.json",
            "class_weights.json",
            "metrics.json",
            "history.csv",
            "history.png",
            "classification_report_val.csv",
            "classification_report_test.csv",
            "confusion_matrix_val.png",
            "confusion_matrix_test.png",
            "preview_val.png",
        ):
            path = save_dir / filename
            if path.exists():
                mlflow.log_artifact(str(path))
        for filename in ("best.pt", "last.pt"):
            path = save_dir / filename
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path="weights")

        summary = {
            "run_id": run.info.run_id,
            "save_dir": str(save_dir),
            "best_weights": str(best_path) if best_path.exists() else None,
            "best_epoch": best_epoch,
            "class_names": class_names,
            "class_counts": report.counts,
            "class_weights": weights_map,
            "strong_classes": strong_names,
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
            "report": report.to_dict(),
        }
        mlflow.log_dict(summary, "experiment_summary.json")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return summary


def load_classifier(
    weights_path: str | Path,
    device: str | torch.device = "cuda",
) -> Tuple[nn.Module, List[str], int]:
    """Загружает best.pt, возвращает (model, class_names, image_size)."""
    target = torch.device(device if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(Path(weights_path), map_location=target)
    class_names = list(checkpoint["class_names"])
    image_size = int(checkpoint.get("image_size", 384))
    model = build_model(
        checkpoint["arch"],
        len(class_names),
        pretrained=False,
        freeze_mode="full",
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.to(target)
    model.eval()
    return model, class_names, image_size


def predict_classifier(
    model: nn.Module,
    image_paths: Sequence[str | Path],
    class_names: Sequence[str],
    image_size: int,
    device: str | torch.device = "cuda",
    topk: int = 3,
) -> List[Dict[str, Any]]:
    target = torch.device(device if torch.cuda.is_available() else "cpu")
    model.to(target)
    model.eval()
    transform = transforms.Compose(
        [
            transforms.Resize(
                image_size + 32, interpolation=InterpolationMode.BICUBIC
            ),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )
    results: List[Dict[str, Any]] = []
    with torch.no_grad():
        for path in image_paths:
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(target)
            probabilities = torch.softmax(model(tensor), dim=1)[0]
            values, indices = probabilities.topk(min(topk, len(class_names)))
            results.append(
                {
                    "path": str(path),
                    "class_name": class_names[int(indices[0])],
                    "confidence": float(values[0]),
                    "topk": [
                        {
                            "class_name": class_names[int(index)],
                            "confidence": float(value),
                        }
                        for value, index in zip(values.tolist(), indices.tolist())
                    ],
                }
            )
    return results

