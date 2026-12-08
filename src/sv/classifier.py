"""Классификатор брендов: обучение, оценка, загрузка."""
from __future__ import annotations

import csv
import gc
import json
import math
import random
import shutil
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

from . import tracking
from .config import ClassifierRun, WEIGHTS_DIR, resolve_path
from .data import ClassificationRecord, scan_classifier

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class Images(Dataset):
    def __init__(
        self,
        records: Sequence[ClassificationRecord],
        base: Any,
        strong: Optional[Any] = None,
        strong_labels: Sequence[int] = (),
    ) -> None:
        self.records = list(records)
        self.base = base
        self.strong = strong
        self.strong_labels = set(strong_labels)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, int]:
        record = self.records[index]
        with Image.open(record.path) as image:
            image = image.convert("RGB")
        transform = self.strong if self.strong is not None and record.label in self.strong_labels else self.base
        return transform(image), record.label


def transforms_for(run: ClassifierRun):
    size = int(run.image_size)
    base = transforms.Compose(
        [
            transforms.RandomResizedCrop(size, scale=(0.65, 1.0), ratio=(0.85, 1.15), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomRotation(12),
            transforms.ColorJitter(0.25, 0.25, 0.25, 0.06),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
            transforms.RandomErasing(p=0.10, value="random"),
        ]
    )
    strong = transforms.Compose(
        [
            transforms.RandomResizedCrop(size, scale=(0.45, 1.0), ratio=(0.75, 1.33), interpolation=InterpolationMode.BICUBIC),
            transforms.RandomRotation(25),
            transforms.ColorJitter(0.45, 0.45, 0.45, 0.12),
            transforms.RandomGrayscale(p=0.10),
            transforms.GaussianBlur(3, sigma=(0.1, 2.0)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
            transforms.RandomErasing(p=0.30, value="random"),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize(size + 32, interpolation=InterpolationMode.BICUBIC),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    return base, strong, eval_tf


def _head_prefix(arch: str) -> str:
    if arch.startswith("resnet"):
        return "fc"
    if arch.startswith("swin"):
        return "head"
    return "classifier"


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
            if isinstance(classifier[index], nn.Linear):
                classifier[index] = nn.Linear(classifier[index].in_features, num_classes)
                return
    raise ValueError(f"Не умею заменить голову: {arch}")


def _apply_freeze(model: nn.Module, arch: str, mode: str) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    if mode == "full":
        for parameter in model.parameters():
            parameter.requires_grad = True
        return
    prefixes = [_head_prefix(arch)]
    if mode == "partial":
        if arch.startswith("resnet"):
            prefixes.append("layer4")
        elif hasattr(model, "features"):
            count = len(model.features)
            prefixes.extend(f"features.{index}" for index in range(max(0, count - 2), count))
    for name, parameter in model.named_parameters():
        if any(name == prefix or name.startswith(f"{prefix}.") for prefix in prefixes):
            parameter.requires_grad = True


def build_model(arch: str, num_classes: int, pretrained: bool, freeze_mode: str) -> nn.Module:
    if arch == "resnet50d":
        import timm

        model = timm.create_model("resnet50d", pretrained=pretrained, num_classes=num_classes)
    else:
        model = get_model(arch, weights="DEFAULT" if pretrained else None)
        _replace_head(model, arch, num_classes)
    _apply_freeze(model, arch, freeze_mode)
    return model


def _loaders(run: ClassifierRun, records: Sequence[ClassificationRecord], class_names: Sequence[str]):
    train_records = [r for r in records if r.split == "train"]
    val_records = [r for r in records if r.split in ("valid", "val")]
    test_records = [r for r in records if r.split == "test"]
    if not train_records:
        raise ValueError("Пустой train split: проверь DatasetClassificationV3.5")
    if not val_records:
        raise ValueError("Пустой valid split: ожидались записи с split='valid'")
    base, strong, eval_tf = transforms_for(run)
    counts = Counter(r.class_name for r in train_records)
    median = sorted(counts.values())[len(counts) // 2] if counts else 0
    strong_names = {name for name, count in counts.items() if count <= median} if run.selective_aug else set()
    strong_labels = [i for i, name in enumerate(class_names) if name in strong_names]
    train_ds = Images(train_records, base, strong if run.selective_aug else None, strong_labels)
    val_ds = Images(val_records, eval_tf)
    test_ds = Images(test_records, eval_tf)

    sampler = None
    if "sampler" in run.imbalance:
        weights = [1.0 / (counts[r.class_name] ** 0.5) for r in train_records]
        sampler = WeightedRandomSampler(weights, num_samples=len(train_records), replacement=True)
    train_loader = DataLoader(
        train_ds,
        batch_size=run.batch,
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=run.workers,
        pin_memory=False,
        persistent_workers=run.workers > 0,
        prefetch_factor=2 if run.workers > 0 else None,
    )
    val_loader = DataLoader(val_ds, batch_size=run.batch, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=run.batch, shuffle=False, num_workers=0) if test_records else None
    return train_loader, val_loader, test_loader, train_records, val_records, strong_names, counts


def _optimizer(model: nn.Module, run: ClassifierRun):
    head = _head_prefix(run.arch)
    head_params, backbone = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (head_params if name == head or name.startswith(f"{head}.") else backbone).append(parameter)
    groups = []
    if backbone:
        groups.append({"params": backbone, "lr": run.lr * 0.1})
    if head_params:
        groups.append({"params": head_params, "lr": run.lr})
    return torch.optim.AdamW(groups or [{"params": [p for p in model.parameters() if p.requires_grad], "lr": run.lr}], weight_decay=run.weight_decay)


def _epoch(model, loader, criterion, optimizer, device, scaler):
    model.train()
    total_loss = correct = total = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=scaler is not None):
            logits = model(images)
            loss = criterion(logits, labels)
        if not torch.isfinite(loss).all():
            raise FloatingPointError("loss стал NaN/Inf")
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()
        total_loss += float(loss.item()) * labels.size(0)
        correct += int((logits.argmax(1) == labels).sum())
        total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def evaluate(model, loader, device, class_names: Sequence[str]):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    y_true, y_pred, probs = [], [], []
    loss_sum = total = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            probability = torch.softmax(logits, dim=1)
            loss_sum += float(loss.item()) * labels.size(0)
            total += labels.size(0)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(1).cpu().tolist())
            probs.append(probability.cpu().numpy())
    if not y_true:
        raise ValueError("evaluate() получил пустой loader: проверь split и пути датасета")
    all_probs = np.concatenate(probs) if probs else np.zeros((0, len(class_names)))
    labels_idx = list(range(len(class_names)))
    metrics = {
        "loss": loss_sum / max(total, 1),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=labels_idx, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, labels=labels_idx, average="weighted", zero_division=0)),
    }
    if len(class_names) >= 3 and y_true:
        try:
            metrics["top3_accuracy"] = float(top_k_accuracy_score(y_true, all_probs, k=3, labels=labels_idx))
        except Exception:
            pass
    report = classification_report(y_true, y_pred, labels=labels_idx, target_names=list(class_names), output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_true, y_pred, labels=labels_idx)
    return metrics, report, matrix, all_probs


def _save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _save_report(report: Dict[str, Any], class_names: Sequence[str], path: Path) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "precision", "recall", "f1-score", "support"])
        for name in class_names:
            row = report.get(name, {})
            writer.writerow([name, row.get("precision", 0), row.get("recall", 0), row.get("f1-score", 0), row.get("support", 0)])


def _save_matrix(matrix: np.ndarray, class_names: Sequence[str], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 8))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Истина")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _save_preview(model, records, class_names, eval_tf, device, path) -> None:
    sample = list(records[:8])
    if not sample:
        return
    fig, axes = plt.subplots(2, 4, figsize=(13, 6))
    axes = axes.ravel()
    with torch.no_grad():
        for axis, record in zip(axes, sample):
            with Image.open(record.path) as image:
                image = image.convert("RGB")
            logits = model(eval_tf(image).unsqueeze(0).to(device))
            pred = int(logits.argmax(1).item())
            axis.imshow(image)
            axis.axis("off")
            axis.set_title(
                f"GT: {record.class_name}\nPred: {class_names[pred]}",
                fontsize=8,
                color="green" if pred == record.label else "red",
            )
    for axis in axes[len(sample):]:
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _checkpoint(model, run, class_names, metrics):
    return {
        "arch": run.arch,
        "state_dict": model.state_dict(),
        "class_names": list(class_names),
        "image_size": run.image_size,
        "metrics": metrics,
        "config": run.to_dict(),
    }


def train_classifier(
    run: ClassifierRun,
    experiment_name: str = "shelfvision-classifier",
    tracking_dir: str | Path = "mlruns",
    run_name: Optional[str] = None,
) -> Dict[str, Any]:
    random.seed(run.seed)
    np.random.seed(run.seed)
    torch.manual_seed(run.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(run.seed)
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
    gc.collect()

    records, report = scan_classifier(run.data_root)
    class_names = list(report.class_names)
    train_loader, val_loader, test_loader, train_records, val_records, strong_names, counts = _loaders(run, records, class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = bool(run.amp and device.type == "cuda")
    model = build_model(run.arch, len(class_names), run.pretrained, run.freeze_mode)
    if run.init_weights:
        path = resolve_path(run.init_weights)
        if path.exists():
            checkpoint = torch.load(path, map_location="cpu")
            state = checkpoint.get("state_dict", checkpoint)
            model_state = model.state_dict()
            compatible = {
                key: value
                for key, value in state.items()
                if key in model_state and tuple(value.shape) == tuple(model_state[key].shape)
            }
            skipped = len(state) - len(compatible)
            model.load_state_dict(compatible, strict=False)
            print(
                f"init_weights: loaded {len(compatible)} tensors, "
                f"skipped {skipped} (classifier head / shape mismatch)"
            )
    model.to(device)
    optimizer = _optimizer(model, run)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, run.epochs))
    scaler = torch.amp.GradScaler("cuda", enabled=amp) if amp else None
    weights = None
    if "loss" in run.imbalance:
        counts = Counter(r.class_name for r in train_records)
        raw = {name: 1.0 / math.sqrt(max(count, 1)) for name, count in counts.items()}
        mean = sum(raw.values()) / max(len(raw), 1)
        weights = torch.tensor([raw.get(name, 1.0) / mean for name in class_names], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=run.label_smoothing)
    save_dir = resolve_path(run.project) / run.name
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path, last_path = save_dir / "best.pt", save_dir / "last.pt"
    history = []
    best_f1, best_epoch, stale = -1.0, 0, 0

    tracking.setup(experiment_name, tracking_dir)
    import mlflow

    with mlflow.start_run(run_name=run_name or run.name) as active:
        mlflow.set_tags(
            {
                "classifier.arch": run.arch,
                "classifier.freeze_mode": run.freeze_mode,
                "classifier.imbalance": run.imbalance,
                "classifier.selective_aug": str(run.selective_aug),
                "dataset.name": run.dataset_name,
                "dataset.version": run.dataset_version,
            }
        )
        commit = tracking.git_commit()
        if commit:
            mlflow.set_tag("git.commit", commit)
        tracking.params(run.to_dict())
        tracking.dictionary(report.to_dict(), "dataset_report.json")
        tracking.dictionary({"class_names": class_names, "counts": report.counts}, "class_names.json")

        for epoch in range(1, run.epochs + 1):
            start = time.perf_counter()
            train_loss, train_acc = _epoch(model, train_loader, criterion, optimizer, device, scaler)
            val_metrics, _, _, _ = evaluate(model, val_loader, device, class_names)
            scheduler.step()
            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_macro_f1": val_metrics["macro_f1"],
                "val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "train_time": time.perf_counter() - start,
            }
            history.append(row)
            tracking.metrics(
                {
                    "epoch/train_loss": train_loss,
                    "epoch/train_accuracy": train_acc,
                    "epoch/val_macro_f1": val_metrics["macro_f1"],
                    "epoch/val_balanced_accuracy": val_metrics["balanced_accuracy"],
                },
                step=epoch,
            )
            print(
                f"epoch {epoch:02d}/{run.epochs} loss={train_loss:.4f} "
                f"acc={train_acc:.4f} val_macro_f1={val_metrics['macro_f1']:.4f}"
            )
            if val_metrics["macro_f1"] > best_f1 + 1e-6:
                best_f1, best_epoch, stale = val_metrics["macro_f1"], epoch, 0
                torch.save(_checkpoint(model, run, class_names, val_metrics), best_path)
            else:
                stale += 1
            if stale >= run.patience:
                print("early stopping")
                break

        torch.save(_checkpoint(model, run, class_names, {"val_macro_f1": best_f1}), last_path)
        if best_path.exists():
            model.load_state_dict(torch.load(best_path, map_location=device)["state_dict"])
        model.eval()
        val_metrics, val_report, val_matrix, _ = evaluate(model, val_loader, device, class_names)
        test_metrics, test_report, test_matrix, _ = (
            evaluate(model, test_loader, device, class_names)
            if test_loader is not None
            else ({}, {}, np.zeros((len(class_names), len(class_names)), dtype=int), None)
        )
        tracking.metrics({f"final_val/{key}": value for key, value in val_metrics.items()})
        tracking.metrics({f"final_test/{key}": value for key, value in test_metrics.items()})
        _save_report(val_report, class_names, save_dir / "classification_report_val.csv")
        _save_report(test_report, class_names, save_dir / "classification_report_test.csv")
        _save_matrix(val_matrix, class_names, save_dir / "confusion_matrix_val.png")
        _save_matrix(test_matrix, class_names, save_dir / "confusion_matrix_test.png")
        _save_json(
            {
                "val": val_metrics,
                "test": test_metrics,
                "val_report": val_report,
                "test_report": test_report,
                "best_epoch": best_epoch,
                "class_counts": report.counts,
                "strong_classes": sorted(strong_names),
            },
            save_dir / "metrics.json",
        )
        with open(save_dir / "history.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
        _, _, eval_tf = transforms_for(run)
        _save_preview(model, val_records, class_names, eval_tf, device, save_dir / "preview_val.png")
        for filename in (
            "dataset_report.json",
            "class_names.json",
            "metrics.json",
            "history.csv",
            "classification_report_val.csv",
            "classification_report_test.csv",
            "confusion_matrix_val.png",
            "confusion_matrix_test.png",
            "preview_val.png",
        ):
            tracking.artifact(save_dir / filename)
        tracking.artifact(best_path, "weights")
        tracking.artifact(last_path, "weights")
        promoted = None
        if run.name.startswith("classifier_final"):
            promoted = WEIGHTS_DIR / "classifier_final.pt"
            promoted.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best_path, promoted)
            tracking.artifact(promoted, "promoted")
        summary = {
            "run_id": active.info.run_id,
            "save_dir": str(save_dir),
            "best_weights": str(best_path) if best_path.exists() else None,
            "promoted_weights": str(promoted) if promoted else None,
            "best_epoch": best_epoch,
            "class_names": class_names,
            "class_counts": report.counts,
            "strong_classes": sorted(strong_names),
            "val_metrics": val_metrics,
            "test_metrics": test_metrics,
        }
        tracking.dictionary(summary, "experiment_summary.json")
        return summary


def load_classifier(weights: str | Path, device: str = "cuda"):
    target = torch.device(device if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(Path(weights), map_location=target)
    class_names = list(checkpoint["class_names"])
    model = build_model(checkpoint["arch"], len(class_names), False, "full")
    model.load_state_dict(checkpoint["state_dict"])
    model.to(target).eval()
    return model, class_names, int(checkpoint.get("image_size", 384))
