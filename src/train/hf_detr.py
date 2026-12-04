"""Обучение DETR/Deformable DETR на transformers.

Поддерживает:
* чтение YOLO-датасета напрямую (без COCO-конвертации);
* full fine-tune, freeze-стратегии (backbone/encoder/decoder) и LoRA;
* AMP + gradient accumulation для 4 ГБ VRAM;
* mAP и метрики подсчёта фейсингов, логирование в MLflow;
* версионирование датасета.

Для RT-DETR обычно проще и стабильнее использовать Ultralytics
(``train_detector`` с ``rtdetr-l.pt``); этот модуль — для сравнения
DETR/Deformable DETR.
"""
from __future__ import annotations

import inspect
import json
import math
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from .. import mlflow_utils
from ..config import PROJECT_ROOT, HFExperimentConfig
from ..dataset.validate import validate_yolo_dataset
from ..dataset.versioning import log_dataset_to_active_run
from ..dataset.yolo import iter_images, read_yolo_label, resolve_split_dirs
from ..eval.counting import evaluate_counting
from ..eval.metrics import evaluate_map, xywhn_to_xyxy
from ..viz import log_training_previews, pick_preview_images
from .strategies import (
    apply_freeze_strategy,
    apply_lora,
    build_param_groups,
    count_trainable_params,
    unfreeze_heads,
)


def _require_torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise ImportError(
            "torch не установлен. Установите CUDA-сборку torch: "
            "https://pytorch.org/get-started/locally/"
        ) from exc
    return torch


def _require_transformers():
    try:
        from transformers import DetrConfig, DetrForObjectDetection, DetrImageProcessor
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise ImportError(
            "transformers не установлен. Установите: pip install transformers"
        ) from exc
    return DetrConfig, DetrImageProcessor, DetrForObjectDetection


def load_detr_model(
    model_name: str,
    class_names: Sequence[str],
    local_files_only: bool = False,
) -> Tuple[Any, Any]:
    """Загружает DETR с явными id2label/label2id.

    В репозитории ``is36e/detr-resnet-50-sku110k`` top-level id2label может
    отсутствовать, из-за чего AutoModelForObjectDetection падает в
    transformers 5.x. Здесь конфиг собирается явно и передаётся в модель.
    """
    DetrConfig, DetrImageProcessor, DetrForObjectDetection = _require_transformers()
    names = list(class_names) or ["Our_brand"]
    id2label = {index: str(name) for index, name in enumerate(names)}
    label2id = {str(name): index for index, name in enumerate(names)}

    # В is36e/detr-resnet-50-sku110k поля backbone/backbone_kwargs = null.
    # transformers 5.x пытается вызвать backbone_kwargs.get(...) и падает.
    try:
        from huggingface_hub import hf_hub_download

        config_path = hf_hub_download(
            repo_id=model_name,
            filename="config.json",
            local_files_only=local_files_only,
        )
        raw_config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        if not isinstance(raw_config.get("backbone_kwargs"), dict):
            raw_config["backbone_kwargs"] = {}
        if raw_config.get("backbone") is None:
            raw_config.pop("backbone", None)
        config = DetrConfig.from_dict(raw_config)
    except Exception as exc:
        print(f"[warn] не удалось подготовить config.json DETR ({exc}); пробую стандартную загрузку")
        config = DetrConfig.from_pretrained(
            model_name, local_files_only=local_files_only
        )
    config.num_labels = len(names)
    config.id2label = id2label
    config.label2id = label2id

    processor = DetrImageProcessor.from_pretrained(
        model_name, local_files_only=local_files_only
    )
    model = DetrForObjectDetection.from_pretrained(
        model_name,
        config=config,
        ignore_mismatched_sizes=True,
        local_files_only=local_files_only,
    )
    model.config.num_labels = len(names)
    model.config.id2label = id2label
    model.config.label2id = label2id
    return processor, model


def _process_image(
    processor: Any,
    image: Any,
    imgsz: int,
    max_size: Optional[int] = None,
) -> Dict[str, Any]:
    """Вызывает image processor с учётом разных форматов аргумента ``size``.

    DETR/Deformable DETR ждут ``shortest_edge/longest_edge``, RT-DETR —
    ``height/width``, часть процессоров вообще не принимает ``size``.
    """
    attempts = (
        {"size": {"shortest_edge": imgsz, "longest_edge": max_size or imgsz}},
        {"size": {"height": imgsz, "width": imgsz}},
        {},
    )
    last_error: Optional[Exception] = None
    for extra in attempts:
        try:
            return processor(images=image, return_tensors="pt", **extra)
        except (KeyError, TypeError, ValueError) as exc:
            last_error = exc
    raise RuntimeError(f"image processor не принял изображение: {last_error}")


class YoloDetrDataset:
    """Датасет YOLO -> DETR-таргеты (нормированные cxcywh)."""

    def __init__(
        self,
        images_dir: str | Path,
        labels_dir: str | Path,
        image_processor: Any,
        imgsz: int = 640,
        max_size: Optional[int] = None,
        skip_empty: bool = False,
    ) -> None:
        images_dir = Path(images_dir)
        labels_dir = Path(labels_dir)
        self.image_processor = image_processor
        self.imgsz = imgsz
        self.max_size = max_size
        self.items: List[Tuple[Path, Path, List[Tuple[int, float, float, float, float]]]] = []
        for image_path in iter_images(images_dir):
            label_path = labels_dir / f"{image_path.stem}.txt"
            boxes = read_yolo_label(label_path)
            if skip_empty and not boxes:
                continue
            self.items.append((image_path, label_path, boxes))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        import torch
        from PIL import Image

        image_path, _, boxes = self.items[index]
        image = Image.open(image_path).convert("RGB")
        width, height = image.size

        pixel = _process_image(
            self.image_processor, image, self.imgsz, self.max_size
        )
        pixel_values = pixel["pixel_values"][0]
        pixel_mask = pixel.get("pixel_mask")
        if pixel_mask is None:
            height_px, width_px = pixel_values.shape[-2:]
            pixel_mask = torch.ones((height_px, width_px), dtype=torch.long)
        else:
            pixel_mask = pixel_mask[0]

        classes = [box[0] for box in boxes]
        coords = [[box[1], box[2], box[3], box[4]] for box in boxes]
        target = {
            "class_labels": torch.tensor(classes, dtype=torch.long),
            "boxes": torch.tensor(coords, dtype=torch.float32).reshape(-1, 4),
        }
        return {
            "pixel_values": pixel_values,
            "pixel_mask": pixel_mask,
            "labels": target,
            "image_id": image_path.stem,
            "orig_size": (height, width),
            "path": str(image_path),
        }


def _collate(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    import torch

    return {
        "pixel_values": torch.stack([item["pixel_values"] for item in batch]),
        "pixel_mask": torch.stack([item["pixel_mask"] for item in batch]),
        "labels": [item["labels"] for item in batch],
        "meta": [
            {
                "image_id": item["image_id"],
                "orig_size": item["orig_size"],
                "path": item["path"],
            }
            for item in batch
        ],
    }


def _seed_everything(torch: Any, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@contextmanager
def _autocast(torch: Any, device: Any, enabled: bool) -> Iterator[None]:
    if enabled:
        try:
            with torch.amp.autocast(device_type=device.type, enabled=True):
                yield
            return
        except AttributeError:
            with torch.cuda.amp.autocast(enabled=True):
                yield
            return
    yield


def _make_grad_scaler(torch: Any, device: Any, enabled: bool):
    try:
        return torch.amp.GradScaler(device.type, enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def _lr_lambda(step: int, warmup: int, total: int, min_ratio: float = 0.01) -> float:
    if step < warmup:
        return float(step) / max(1, warmup)
    progress = (step - warmup) / max(1, total - warmup)
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _to_numpy(tensor: Any) -> np.ndarray:
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu().numpy()
    return np.asarray(tensor)


def _forward_uses_pixel_mask(model: Any) -> bool:
    try:
        return "pixel_mask" in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        return True


def _post_process(
    processor: Any,
    outputs: Any,
    target_sizes: Sequence[Tuple[int, int]],
    conf: float,
    max_det: int,
) -> List[Dict[str, Any]]:
    try:
        return processor.post_process_object_detection(
            outputs, target_sizes=list(target_sizes), threshold=conf
        )
    except TypeError:
        pass
    try:
        processed = processor.post_process_object_detection(
            outputs, target_sizes=list(target_sizes), top_k=max_det
        )
    except TypeError:
        processed = processor.post_process_object_detection(
            outputs, target_sizes=list(target_sizes)
        )
    filtered: List[Dict[str, Any]] = []
    for item in processed:
        scores = item["scores"]
        mask = scores >= conf
        filtered.append({key: value[mask] for key, value in item.items()})
    return filtered


def _evaluate(
    model: Any,
    processor: Any,
    loader: Any,
    device: Any,
    conf: float,
    max_det: int,
    num_classes: int,
    use_pixel_mask: bool,
) -> Tuple[Dict[str, object], Dict[str, object]]:
    torch = _require_torch()
    model.eval()
    gt_by_image: Dict[str, np.ndarray] = {}
    pred_by_image: Dict[str, np.ndarray] = {}

    with torch.no_grad():
        for batch in loader:
            pixel_values = batch["pixel_values"].to(device)
            kwargs: Dict[str, Any] = {"pixel_values": pixel_values}
            if use_pixel_mask:
                kwargs["pixel_mask"] = batch["pixel_mask"].to(device)
            outputs = model(**kwargs)

            target_sizes = [tuple(meta["orig_size"]) for meta in batch["meta"]]
            processed = _post_process(processor, outputs, target_sizes, conf, max_det)

            for item, meta in zip(processed, batch["meta"]):
                boxes = _to_numpy(item["boxes"])
                scores = _to_numpy(item["scores"])
                labels = _to_numpy(item["labels"])
                if len(boxes):
                    pred = np.concatenate(
                        [boxes, scores[:, None], labels[:, None].astype(float)], axis=1
                    )
                else:
                    pred = np.zeros((0, 6), dtype=np.float64)
                pred_by_image[meta["image_id"]] = pred[:max_det]

            for target, meta in zip(batch["labels"], batch["meta"]):
                boxes = _to_numpy(target["boxes"]).reshape(-1, 4)
                classes = _to_numpy(target["class_labels"]).reshape(-1)
                height, width = meta["orig_size"]
                if len(boxes):
                    xyxy = xywhn_to_xyxy(boxes, width, height)
                    gt = np.concatenate([xyxy, classes[:, None].astype(float)], axis=1)
                else:
                    gt = np.zeros((0, 5), dtype=np.float64)
                gt_by_image[meta["image_id"]] = gt

    metrics = evaluate_map(gt_by_image, pred_by_image, num_classes=num_classes)
    gt_counts = {key: int(len(value)) for key, value in gt_by_image.items()}
    pred_counts = {key: int(len(value)) for key, value in pred_by_image.items()}
    counting = evaluate_counting(gt_counts, pred_counts)
    return metrics, counting


def _write_counting_csv(counting: Dict[str, object], path: Path) -> None:
    rows = counting.get("per_image") or []
    if not rows:
        return
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train_hf_detr(
    cfg: HFExperimentConfig,
    data_yaml: Optional[str | Path] = None,
    experiment_name: str = "shelfvision-hf-detr",
    tracking_dir: str | Path = "mlruns",
    run_name: Optional[str] = None,
    log_dataset: bool = True,
) -> Dict[str, Any]:
    """Обучает HF-детектор по конфигу и логирует всё в MLflow."""
    torch = _require_torch()
    from torch.utils.data import DataLoader

    data_yaml = Path(data_yaml) if data_yaml else cfg.data.data_yaml
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml не найден: {data_yaml}")

    class_names = list(cfg.data.class_names)
    num_classes = len(class_names)
    if cfg.model.epochs < 1:
        raise ValueError("epochs должен быть >= 1")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = bool(cfg.model.amp and device.type == "cuda")
    _seed_everything(torch, cfg.model.seed)

    processor, model = load_detr_model(cfg.model.model_name, class_names)
    if cfg.model.grad_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    if cfg.model.lora:
        model = apply_lora(
            model,
            r=cfg.model.lora_r,
            alpha=cfg.model.lora_alpha,
            dropout=cfg.model.lora_dropout,
            target_modules=cfg.model.lora_target_modules,
        )
        unfrozen = unfreeze_heads(model)
        freeze_info = {
            "strategy": "lora",
            "trainable_tensors": -1,
            "frozen_tensors": -1,
            "unfrozen_heads": unfrozen,
        }
    else:
        freeze_info = apply_freeze_strategy(model, cfg.model.freeze_strategy)
        freeze_info["strategy"] = cfg.model.freeze_strategy

    trainable = count_trainable_params(model)
    if trainable["trainable"] <= 0:
        raise RuntimeError("Нет обучаемых параметров — проверьте freeze-стратегию")

    model.to(device)
    use_pixel_mask = _forward_uses_pixel_mask(model)

    train_images, train_labels = resolve_split_dirs(cfg.data.dataset_dir, cfg.data.train_split)
    val_images, val_labels = resolve_split_dirs(cfg.data.dataset_dir, cfg.data.val_split)
    test_images, test_labels = resolve_split_dirs(
        cfg.data.dataset_dir, cfg.data.test_split or cfg.data.val_split
    )
    if train_images is None or train_labels is None:
        raise FileNotFoundError(f"Не найден train-сплит в {cfg.data.dataset_dir}")
    if val_images is None or val_labels is None:
        raise FileNotFoundError(f"Не найден val-сплит в {cfg.data.dataset_dir}")

    train_ds = YoloDetrDataset(
        train_images,
        train_labels,
        processor,
        cfg.model.imgsz,
        max_size=cfg.model.max_size,
        skip_empty=cfg.model.skip_empty_train,
    )
    val_ds = YoloDetrDataset(
        val_images,
        val_labels,
        processor,
        cfg.model.imgsz,
        max_size=cfg.model.max_size,
        skip_empty=False,
    )
    test_ds = (
        YoloDetrDataset(
            test_images,
            test_labels,
            processor,
            cfg.model.imgsz,
            max_size=cfg.model.max_size,
            skip_empty=False,
        )
        if test_images is not None and test_labels is not None
        else None
    )
    if len(train_ds) == 0:
        raise RuntimeError("Train-сплит пуст (нет изображений с боксами)")

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.model.batch,
        shuffle=True,
        num_workers=cfg.model.workers,
        collate_fn=_collate,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.model.batch,
        shuffle=False,
        num_workers=cfg.model.workers,
        collate_fn=_collate,
    )
    test_loader = (
        DataLoader(
            test_ds,
            batch_size=cfg.model.batch,
            shuffle=False,
            num_workers=cfg.model.workers,
            collate_fn=_collate,
        )
        if test_ds is not None
        else None
    )

    optimizer = torch.optim.AdamW(
        build_param_groups(
            model,
            base_lr=cfg.model.lr,
            head_lr_mult=cfg.model.head_lr_mult,
            weight_decay=cfg.model.weight_decay,
        )
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, cfg.model.grad_accum)))
    total_steps = steps_per_epoch * cfg.model.epochs
    warmup_steps = max(1, int(total_steps * cfg.model.warmup_ratio))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: _lr_lambda(step, warmup_steps, total_steps)
    )
    scaler = _make_grad_scaler(torch, device, amp_enabled)

    output_dir = Path(cfg.model.project)
    if not output_dir.is_absolute():
        output_dir = PROJECT_ROOT / output_dir
    output_dir = output_dir / cfg.model.name
    weights_dir = output_dir / "weights"
    weights_dir.mkdir(parents=True, exist_ok=True)
    previews = pick_preview_images(
        cfg.data.dataset_dir,
        split=cfg.data.val_split,
        limit=int(getattr(cfg.model, "preview_images", 2) or 0),
    )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    history: List[Dict[str, float]] = []
    best_score = -1.0
    best_val_metrics: Dict[str, object] = {}
    best_val_counting: Dict[str, object] = {}

    def optimizer_step() -> None:
        if amp_enabled:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()

    with mlflow_utils.start_run(
        cfg,
        run_name=run_name or cfg.name,
        tracking_dir=tracking_dir,
        experiment_name=experiment_name,
        extra_tags={
            "detector.family": "hf_detr",
            "detector.model": cfg.model.model_name,
            "detector.freeze_mode": "lora"
            if cfg.model.lora
            else ("full" if cfg.model.freeze_strategy == "none" else cfg.model.freeze_strategy),
        },
    ) as run:
        mlflow = mlflow_utils._require_mlflow()
        if log_dataset:
            try:
                report = validate_yolo_dataset(
                    cfg.data.dataset_dir,
                    cfg.data.splits(),
                    cfg.data.class_names,
                )
                log_dataset_to_active_run(cfg.data, report)
            except Exception as exc:
                print(f"[warn] не удалось залогировать версию датасета: {exc}")
        mlflow.log_artifact(str(data_yaml), artifact_path="dataset")
        mlflow_utils.log_metrics(
            {
                "model/trainable_params": trainable["trainable"],
                "model/total_params": trainable["total"],
                "model/trainable_pct": trainable["trainable_pct"],
            }
        )

        for epoch in range(1, cfg.model.epochs + 1):
            model.train()
            running_loss = 0.0
            batches = 0
            optimizer.zero_grad(set_to_none=True)

            for step, batch in enumerate(train_loader, start=1):
                pixel_values = batch["pixel_values"].to(device)
                kwargs: Dict[str, Any] = {"pixel_values": pixel_values}
                if use_pixel_mask:
                    kwargs["pixel_mask"] = batch["pixel_mask"].to(device)
                labels = [
                    {key: value.to(device) for key, value in target.items()}
                    for target in batch["labels"]
                ]

                with _autocast(torch, device, amp_enabled):
                    outputs = model(**kwargs, labels=labels)
                    loss = outputs.loss
                    if isinstance(loss, dict):
                        loss = sum(value for value in loss.values() if torch.is_tensor(value))
                    loss = loss / max(1, cfg.model.grad_accum)

                scaler.scale(loss).backward()
                running_loss += float(loss.detach()) * max(1, cfg.model.grad_accum)
                batches += 1

                if step % cfg.model.grad_accum == 0:
                    optimizer_step()

            if len(train_loader) % cfg.model.grad_accum != 0:
                optimizer_step()

            train_loss = running_loss / max(1, batches)
            row: Dict[str, float] = {
                "epoch": float(epoch),
                "train_loss": train_loss,
                "lr": float(optimizer.param_groups[0]["lr"]),
            }

            if epoch % max(1, cfg.model.eval_every) == 0 or epoch == cfg.model.epochs:
                metrics, counting = _evaluate(
                    model,
                    processor,
                    val_loader,
                    device,
                    cfg.model.conf,
                    cfg.model.max_det,
                    num_classes,
                    use_pixel_mask,
                )
                row.update(
                    {
                        "val_mAP50": float(metrics["mAP50"]),
                        "val_mAP50-95": float(metrics["mAP50-95"]),
                        "val_precision50": float(metrics.get("precision@0.5", 0.0)),
                        "val_recall50": float(metrics.get("recall@0.5", 0.0)),
                        "val_f150": float(metrics.get("f1@0.5", 0.0)),
                        "count_mae": float(counting["metrics"]["mae"]),
                        "count_rmse": float(counting["metrics"]["rmse"]),
                        "count_exact": float(counting["metrics"]["exact_match"]),
                    }
                )
                preview_every = int(getattr(cfg.model, "preview_every", 0) or 0)
                if preview_every > 0 and epoch % preview_every == 0 and previews:
                    predictor = {
                        "family": "hf_detr",
                        "model": model,
                        "processor": processor,
                        "process_image": _process_image,
                        "imgsz": cfg.model.imgsz,
                        "max_size": cfg.model.max_size or 1333,
                        "device": str(device),
                    }
                    log_training_previews(
                        mlflow,
                        predictor,
                        previews,
                        output_dir / "previews",
                        epoch=epoch,
                        label=cfg.model.name,
                        conf=cfg.model.conf,
                        max_det=cfg.model.max_det,
                    )
                for class_id, ap in metrics["per_class_AP50-95"].items():
                    mlflow.log_metric(f"hf/AP50-95_class{class_id}", float(ap), step=epoch)
                if float(metrics["mAP50-95"]) > best_score:
                    best_score = float(metrics["mAP50-95"])
                    best_val_metrics = metrics
                    best_val_counting = counting
                    torch.save(model.state_dict(), weights_dir / "best.pt")

            mlflow_utils.log_metrics(
                {
                    f"hf/{key}": value
                    for key, value in row.items()
                    if isinstance(value, (int, float))
                },
                step=epoch,
            )
            torch.save(model.state_dict(), weights_dir / "last.pt")
            history.append(row)
            print(
                f"[{cfg.model.name}] epoch {epoch}/{cfg.model.epochs} "
                f"loss={train_loss:.4f} "
                + (
                    f"mAP50={row['val_mAP50']:.4f} mAP50-95={row['val_mAP50-95']:.4f} "
                    f"count_mae={row['count_mae']:.3f}"
                    if "val_mAP50" in row
                    else ""
                )
            )

        best_path = weights_dir / "best.pt"
        if best_val_metrics:
            val_counting_metrics = best_val_counting.get("metrics", {}) if best_val_counting else {}
            mlflow_utils.log_metrics(
                {
                    "final_val/mAP50": float(best_val_metrics["mAP50"]),
                    "final_val/mAP50-95": float(best_val_metrics["mAP50-95"]),
                    "final_val/precision50": float(
                        best_val_metrics.get("precision@0.5", 0.0)
                    ),
                    "final_val/recall50": float(best_val_metrics.get("recall@0.5", 0.0)),
                    "final_val/f150": float(best_val_metrics.get("f1@0.5", 0.0)),
                    "final_val/count_mae": float(val_counting_metrics.get("mae", 0.0)),
                    "final_val/count_rmse": float(val_counting_metrics.get("rmse", 0.0)),
                    "final_val/count_exact": float(
                        val_counting_metrics.get("exact_match", 0.0)
                    ),
                }
            )
        test_metrics: Dict[str, object] = {}
        test_counting: Dict[str, object] = {}
        if best_path.exists():
            try:
                model.load_state_dict(torch.load(best_path, map_location=device))
            except Exception:
                pass
        if test_loader is not None:
            test_metrics, test_counting = _evaluate(
                model,
                processor,
                test_loader,
                device,
                cfg.model.conf,
                cfg.model.max_det,
                num_classes,
                use_pixel_mask,
            )
            mlflow_utils.log_metrics(
                {
                    "final_test/mAP50": float(test_metrics["mAP50"]),
                    "final_test/mAP50-95": float(test_metrics["mAP50-95"]),
                    "final_test/precision50": float(test_metrics.get("precision@0.5", 0.0)),
                    "final_test/recall50": float(test_metrics.get("recall@0.5", 0.0)),
                    "final_test/f150": float(test_metrics.get("f1@0.5", 0.0)),
                    "final_test/tp50": float(test_metrics.get("tp@0.5", 0.0)),
                    "final_test/fp50": float(test_metrics.get("fp@0.5", 0.0)),
                    "final_test/fn50": float(test_metrics.get("fn@0.5", 0.0)),
                    "final_test/count_mae": float(test_counting["metrics"]["mae"]),
                    "final_test/count_rmse": float(test_counting["metrics"]["rmse"]),
                    "final_test/count_exact": float(test_counting["metrics"]["exact_match"]),
                    "final_test/count_bias": float(test_counting["metrics"].get("bias", 0.0)),
                }
            )
            counting_csv = output_dir / "counting_test.csv"
            _write_counting_csv(test_counting, counting_csv)
            if counting_csv.exists():
                mlflow.log_artifact(str(counting_csv))

        mlflow.log_dict({"history": history}, "training_history.json")
        (output_dir / "training_history.json").write_text(
            json.dumps({"history": history}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        mlflow_utils.log_json(freeze_info, "freeze_info.json")
        if test_metrics:
            mlflow.log_dict(
                {"metrics": test_metrics, "counting": test_counting},
                "final_test.json",
            )
        if best_path.exists():
            mlflow.log_artifact(str(best_path), artifact_path="weights")

        return {
            "run_id": run.info.run_id,
            "best_weights": str(best_path) if best_path.exists() else None,
            "best_mAP50-95": best_score,
            "val_metrics": best_val_metrics,
            "val_counting": best_val_counting,
            "test_metrics": test_metrics,
            "test_counting": test_counting,
            "history": history,
            "device": str(device),
            "freeze": freeze_info,
            "trainable": trainable,
            "model_name": cfg.model.model_name,
        }
