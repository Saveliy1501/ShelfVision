"""Плоские конфиги и пресеты. Без вложенных DataConfig/DetectorConfig."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = PROJECT_ROOT / "weights"

DEFAULT_DETECTOR_ROOT = "D:/ShelfVision/DatasetV5.5"
DEFAULT_CLASSIFIER_ROOT = "D:/ShelfVision/DatasetClassificationV3.5"

DETECTOR_PRESETS: Dict[str, Dict[str, Any]] = {
    "yolo11n": {"model": "weights/yolo11n.pt", "batch": 4},
    "yolo11s": {"model": "weights/yolo11s.pt", "batch": 2},
}

CLASSIFIER_PRESETS: Dict[str, Dict[str, Any]] = {
    "convnext_tiny": {"batch": 8, "lr": 1e-4, "image_size": 384},
    "swin_t": {"batch": 4, "lr": 1e-4, "image_size": 384},
    "efficientnet_v2_s": {"batch": 8, "lr": 2e-4, "image_size": 384},
    "resnet50d": {"batch": 8, "lr": 2e-4, "image_size": 384},
}

# Более сильная аугментация, чем в старом пайплайне.
DETECTOR_AUGMENT: Dict[str, float] = {
    "hsv_h": 0.02,
    "hsv_s": 0.8,
    "hsv_v": 0.5,
    "degrees": 10.0,
    "translate": 0.15,
    "scale": 0.6,
    "shear": 2.0,
    "perspective": 0.0005,
    "flipud": 0.0,
    "fliplr": 0.5,
    "mosaic": 1.0,
    "mixup": 0.15,
    "copy_paste": 0.1,
}


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass
class DetectorRun:
    data_root: str = DEFAULT_DETECTOR_ROOT
    name: str = "detector"
    model: str = "weights/yolo11s.pt"
    class_names: List[str] = field(default_factory=lambda: ["Our_brand"])
    dataset_name: str = "shelf_v5_5"
    dataset_version: str = "v5.5"
    epochs: int = 150
    batch: int = 2
    imgsz: int = 640
    device: str = "0"
    amp: bool = False
    workers: int = 0
    patience: int = 30
    init_weights: Optional[str] = None
    project: str = str(PROJECT_ROOT / "runs" / "detect")
    augment: Dict[str, float] = field(default_factory=lambda: dict(DETECTOR_AUGMENT))
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClassifierRun:
    data_root: str = DEFAULT_CLASSIFIER_ROOT
    name: str = "classifier"
    arch: str = "convnext_tiny"
    dataset_name: str = "shelf_classification"
    dataset_version: str = "v3.5"
    epochs: int = 30
    batch: int = 8
    image_size: int = 384
    lr: float = 1e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    freeze_mode: str = "full"
    imbalance: str = "sampler_loss"
    selective_aug: bool = True
    amp: bool = False
    workers: int = 2
    patience: int = 8
    pretrained: bool = True
    init_weights: Optional[str] = None
    project: str = str(PROJECT_ROOT / "runs" / "classifier")
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
