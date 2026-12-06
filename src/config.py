"""Конфигурации данных и экспериментов ShelfVision.

Все параметры собраны в dataclass'ах: их удобно логировать в MLflow,
сохранять в YAML и переиспользовать в матрице экспериментов.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_DATASET_ROOT = "D:/ShelfVision/DataserV4"
DEFAULT_CLASSIFIER_ROOT = "D:/ShelfVision/DatasetClassificationV1"

WEIGHT_DIR = "weights"

# Готовые пресеты детекторов. init_weights — локальный файл, который
# скачивается из Hugging Face при первом запуске (см. src/weights.py).
DETECTOR_PRESETS: Dict[str, Dict[str, Any]] = {
    "yolo11n_sku110k": {
        "model": "weights/yolo11n.pt",
        "family": "yolo",
        "init_weights": "weights/sku110k-yolo11-n640.pt",
        "note": "YOLO11n, инициализация весами SKU-110K (1 класс object)",
    },
    "yolo11s_sku110k": {
        "model": "weights/yolo11s.pt",
        "family": "yolo",
        "init_weights": "weights/sku110k-yolo11-s640.pt",
        "note": "YOLO11s, инициализация весами SKU-110K",
    },
    "yolo11n_coco": {
        "model": "weights/yolo11n.pt",
        "family": "yolo",
        "note": "YOLO11n, инициализация весами COCO",
    },
    "yolo11s_coco": {
        "model": "weights/yolo11s.pt",
        "family": "yolo",
        "note": "YOLO11s, инициализация весами COCO",
    },
    "rtdetr_l_coco": {
        "model": "weights/rtdetr-l.pt",
        "family": "rtdetr",
        "note": "RT-DETR-L, инициализация весами COCO (тяжелее, может не влезть в 4 ГБ)",
    },
    "rtdetr_x_coco": {
        "model": "weights/rtdetr-x.pt",
        "family": "rtdetr",
        "note": "RT-DETR-X, инициализация весами COCO (для 4 ГБ не рекомендуется)",
    },
}

# Режимы дообучения Ultralytics. freeze — число первых слоёв, которые
# замораживаются (0 = полное дообучение).
FINETUNE_PRESETS: Dict[str, Dict[str, Any]] = {
    "full": {"freeze": 0, "lr0": 0.01, "note": "полное дообучение"},
    "partial": {"freeze": 5, "lr0": 0.005, "note": "заморожена начальная часть backbone"},
    "backbone": {"freeze": 10, "lr0": 0.003, "note": "заморожен backbone"},
    "aggressive": {"freeze": 15, "lr0": 0.002, "note": "заморожено почти всё, кроме головы"},
}

# Классификатор брендов. batch подобран под GTX 1650 4 ГБ и image_size=384.
# torchvision-веса скачиваются в кэш torch, resnet50d — через timm.
CLASSIFIER_PRESETS: Dict[str, Dict[str, Any]] = {
    "convnext_tiny": {
        "arch": "convnext_tiny",
        "batch": 8,
        "lr": 1e-4,
        "image_size": 384,
        "note": "ConvNeXt-Tiny, torchvision",
    },
    "swin_t": {
        "arch": "swin_t",
        "batch": 4,
        "lr": 1e-4,
        "image_size": 384,
        "note": "Swin Transformer Tiny, torchvision",
    },
    "efficientnet_v2_s": {
        "arch": "efficientnet_v2_s",
        "batch": 8,
        "lr": 2e-4,
        "image_size": 384,
        "note": "EfficientNetV2-S, torchvision",
    },
    "resnet50d": {
        "arch": "resnet50d",
        "batch": 8,
        "lr": 2e-4,
        "image_size": 384,
        "note": "ResNet-50d, timm",
    },
    # Быстрый baseline только для абляции дисбаланса, не для финальной матрицы.
    "resnet18": {
        "arch": "resnet18",
        "batch": 32,
        "lr": 3e-4,
        "image_size": 384,
        "note": "быстрый baseline для ablation",
    },
}

# Те же режимы, что у детектора: full / partial / backbone / aggressive.
# lr_mult и backbone_lr_mult задают дифференцированный learning rate.
CLASSIFIER_FINETUNE_PRESETS: Dict[str, Dict[str, Any]] = {
    "full": {
        "lr_mult": 1.0,
        "backbone_lr_mult": 0.1,
        "note": "полное дообучение",
    },
    "partial": {
        "lr_mult": 0.5,
        "backbone_lr_mult": 0.05,
        "note": "последний блок + голова",
    },
    "backbone": {
        "lr_mult": 0.3,
        "backbone_lr_mult": 0.0,
        "note": "заморожен backbone, обучается только голова",
    },
    "aggressive": {
        "lr_mult": 0.2,
        "backbone_lr_mult": 0.0,
        "note": "почти всё заморожено, маленький lr головы",
    },
}

CLASSIFIER_FREEZE_MODES = tuple(CLASSIFIER_FINETUNE_PRESETS)
CLASSIFIER_IMBALANCE_STRATEGIES = ("none", "sampler", "loss", "sampler_loss")


def flatten_dict(data: Dict[str, Any], parent: str = "", sep: str = ".") -> Dict[str, Any]:
    """Разворачивает вложенный словарь в плоский (для mlflow.log_params)."""
    out: Dict[str, Any] = {}
    for key, value in data.items():
        full_key = f"{parent}{sep}{key}" if parent else str(key)
        if isinstance(value, dict):
            out.update(flatten_dict(value, full_key, sep))
        else:
            out[full_key] = value
    return out


def resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


@dataclass
class DataConfig:
    """Пути и параметры уже готового YOLO-датасета на диске D."""

    root: str = DEFAULT_DATASET_ROOT
    dataset_name: str = "shelf_v4"
    dataset_version: str = "v4"
    class_names: List[str] = field(default_factory=lambda: ["Our_brand"])
    train_split: str = "train"
    val_split: str = "valid"
    test_split: str = "test"

    @property
    def dataset_dir(self) -> Path:
        return resolve_path(self.root)

    @property
    def data_yaml(self) -> Path:
        return self.dataset_dir / "data.yaml"

    @property
    def num_classes(self) -> int:
        return len(self.class_names)

    def splits(self) -> Dict[str, str]:
        result = {"train": self.train_split, "val": self.val_split}
        if self.test_split:
            result["test"] = self.test_split
        return result


@dataclass
class ClassifierDataConfig:
    """Готовая папка классификатора: split/класс/изображения."""

    root: str = DEFAULT_CLASSIFIER_ROOT
    dataset_name: str = "shelf_classification"
    dataset_version: str = "v1"
    train_split: str = "train"
    val_split: str = "valid"
    test_split: str = "test"
    excluded_classes: List[str] = field(default_factory=lambda: ["Unlabeled"])

    @property
    def dataset_dir(self) -> Path:
        return resolve_path(self.root)

    def splits(self) -> Dict[str, str]:
        result = {"train": self.train_split, "val": self.val_split}
        if self.test_split:
            result["test"] = self.test_split
        return result


@dataclass
class ClassifierAugmentConfig:
    """Базовая и усиленная аугментация для классификатора.

    Усиленная аугментация применяется выборочно к миноритарным классам:
    это не раздувает датасет копиями и не меняет валидацию.
    """

    base_scale: Tuple[float, float] = (0.7, 1.0)
    strong_scale: Tuple[float, float] = (0.5, 1.0)
    rotation: float = 10.0
    strong_rotation: float = 20.0
    color_jitter: float = 0.2
    strong_color_jitter: float = 0.4
    random_erasing: float = 0.10
    strong_random_erasing: float = 0.25
    selective: bool = True
    strong_quantile: float = 0.5


@dataclass
class ClassifierImbalanceConfig:
    """Компенсация дисбаланса классов."""

    strategy: str = "sampler_loss"
    sampler_power: float = 0.5
    loss_weighting: str = "sqrt_inverse"
    beta: float = 0.999


@dataclass
class ClassifierConfig:
    """Параметры обучения одного классификатора."""

    arch: str = "resnet18"
    image_size: int = 384
    epochs: int = 25
    batch: int = 32
    lr: float = 3e-4
    lr_mult: float = 1.0
    backbone_lr_mult: float = 0.1
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    freeze_mode: str = "full"
    warmup_epochs: int = 2
    pretrained: bool = True
    init_weights: Optional[str] = None
    # На GTX 1650 AMP для классификатора даёт NaN на первом батче.
    # Детекторы тоже учатся с amp=False; оставляем AMP опциональным.
    amp: bool = False
    # Windows + ????????? pagefile: ??????? ?????? ? shared memory error 1455.
    # RAM ??????????? ? ?????????? 2 ??????? ??? overlap ???????? ??????.
    workers: int = 2
    device: str = "cuda"
    seed: int = 42
    patience: int = 7
    preview_images: int = 8
    project: str = str(PROJECT_ROOT / "runs" / "classifier")
    name: str = "clf_exp"


@dataclass
class ClassifierExperimentConfig:
    """Полный конфиг эксперимента классификатора."""

    name: str = "clf_exp"
    data: ClassifierDataConfig = field(default_factory=ClassifierDataConfig)
    model: ClassifierConfig = field(default_factory=ClassifierConfig)
    augment: ClassifierAugmentConfig = field(default_factory=ClassifierAugmentConfig)
    imbalance: ClassifierImbalanceConfig = field(
        default_factory=ClassifierImbalanceConfig
    )
    tags: Dict[str, str] = field(default_factory=dict)
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_flat_dict(self) -> Dict[str, Any]:
        return flatten_dict(self.to_dict())

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ClassifierExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            name=raw.get("name", "clf_exp"),
            data=ClassifierDataConfig(**raw.get("data", {})),
            model=ClassifierConfig(**raw.get("model", {})),
            augment=ClassifierAugmentConfig(**raw.get("augment", {})),
            imbalance=ClassifierImbalanceConfig(**raw.get("imbalance", {})),
            tags=raw.get("tags", {}) or {},
            seed=raw.get("seed", 42),
        )


@dataclass
class AugmentConfig:
    """Аугментации Ultralytics (для YOLO / RT-DETR)."""

    hsv_h: float = 0.015
    hsv_s: float = 0.7
    hsv_v: float = 0.4
    degrees: float = 5.0
    translate: float = 0.1
    scale: float = 0.5
    shear: float = 0.0
    perspective: float = 0.0
    flipud: float = 0.0
    fliplr: float = 0.5
    mosaic: float = 1.0
    mixup: float = 0.1
    copy_paste: float = 0.0

    def to_ultralytics(self) -> Dict[str, float]:
        return asdict(self)


@dataclass
class DetectorConfig:
    """Параметры обучения детектора Ultralytics (YOLO / RT-DETR)."""

    model: str = "weights/yolo11n.pt"
    family: str = "yolo"
    init_weights: Optional[str] = None
    imgsz: int = 640
    epochs: int = 100
    batch: int = 8
    lr0: float = 0.01
    lrf: float = 0.01
    optimizer: str = "auto"
    weight_decay: float = 0.0005
    warmup_epochs: float = 3.0
    patience: int = 30
    freeze: int = 0
    freeze_mode: str = "full"
    amp: bool = True
    workers: int = 0
    device: str = "0"
    seed: int = 42
    project: str = str(PROJECT_ROOT / "runs" / "detect")
    name: str = "exp"
    cache: str = "disk"
    rect: bool = True
    val_conf: float = 0.001
    count_conf: float = 0.25
    count_iou: float = 0.6
    max_det: int = 300
    preview_every: int = 5
    preview_images: int = 2

    def to_ultralytics(self) -> Dict[str, Any]:
        return {
            "imgsz": self.imgsz,
            "epochs": self.epochs,
            "batch": self.batch,
            "lr0": self.lr0,
            "lrf": self.lrf,
            "optimizer": self.optimizer,
            "weight_decay": self.weight_decay,
            "warmup_epochs": self.warmup_epochs,
            "patience": self.patience,
            "freeze": self.freeze,
            "amp": self.amp,
            "workers": self.workers,
            "device": self.device,
            "seed": self.seed,
            "project": self.project,
            "name": self.name,
            "cache": self.cache,
            "rect": self.rect,
            "exist_ok": True,
            "verbose": True,
            "plots": True,
            "save": True,
            "val": True,
        }


@dataclass
class ExperimentConfig:
    """Полный конфиг одного эксперимента Ultralytics."""

    name: str = "exp"
    data: DataConfig = field(default_factory=DataConfig)
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    augment: AugmentConfig = field(default_factory=AugmentConfig)
    tags: Dict[str, str] = field(default_factory=dict)
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_flat_dict(self) -> Dict[str, Any]:
        return flatten_dict(self.to_dict())

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            name=raw.get("name", "exp"),
            data=DataConfig(**raw.get("data", {})),
            detector=DetectorConfig(**raw.get("detector", {})),
            augment=AugmentConfig(**raw.get("augment", {})),
            tags=raw.get("tags", {}) or {},
            seed=raw.get("seed", 42),
        )


@dataclass
class HFDetrConfig:
    """Параметры обучения DETR/Deformable DETR на transformers."""

    model_name: str = "is36e/detr-resnet-50-sku110k"
    imgsz: int = 640
    max_size: Optional[int] = 1333
    epochs: int = 50
    batch: int = 1
    lr: float = 1e-4
    head_lr_mult: float = 5.0
    weight_decay: float = 1e-4
    warmup_ratio: float = 0.05
    grad_accum: int = 8
    freeze_strategy: str = "none"
    lora: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    lora_target_modules: Optional[List[str]] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    grad_checkpointing: bool = False
    amp: bool = True
    workers: int = 0
    seed: int = 42
    conf: float = 0.25
    max_det: int = 300
    eval_every: int = 1
    skip_empty_train: bool = True
    preview_every: int = 5
    preview_images: int = 2
    project: str = str(PROJECT_ROOT / "runs" / "hf_detr")
    name: str = "exp"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class HFExperimentConfig:
    """Полный конфиг эксперимента для HF-детектора."""

    name: str = "hf_detr_exp"
    data: DataConfig = field(default_factory=DataConfig)
    model: HFDetrConfig = field(default_factory=HFDetrConfig)
    tags: Dict[str, str] = field(default_factory=dict)
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def to_flat_dict(self) -> Dict[str, Any]:
        return flatten_dict(self.to_dict())

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            yaml.safe_dump(self.to_dict(), allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "HFExperimentConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls(
            name=raw.get("name", "hf_detr_exp"),
            data=DataConfig(**raw.get("data", {})),
            model=HFDetrConfig(**raw.get("model", {})),
            tags=raw.get("tags", {}) or {},
            seed=raw.get("seed", 42),
        )


def build_yolo_experiment(
    detector_preset: str = "yolo11n_sku110k",
    finetune_preset: str = "full",
    data: Optional[DataConfig] = None,
    name: Optional[str] = None,
    **overrides: Any,
) -> ExperimentConfig:
    """Собирает ExperimentConfig из пресетов детектора и режима дообучения."""
    if detector_preset not in DETECTOR_PRESETS:
        raise ValueError(
            f"Неизвестный детектор '{detector_preset}'. Доступно: {sorted(DETECTOR_PRESETS)}"
        )
    if finetune_preset not in FINETUNE_PRESETS:
        raise ValueError(
            f"Неизвестный режим '{finetune_preset}'. Доступно: {sorted(FINETUNE_PRESETS)}"
        )

    data = data or DataConfig()
    detector_kwargs = dict(DETECTOR_PRESETS[detector_preset])
    detector_kwargs.pop("note", None)
    finetune_kwargs = dict(FINETUNE_PRESETS[finetune_preset])
    finetune_kwargs.pop("note", None)
    detector_kwargs.update(finetune_kwargs)
    detector_kwargs["freeze_mode"] = finetune_preset
    detector_kwargs["name"] = name or f"{detector_preset}_{finetune_preset}"
    detector_kwargs.update(overrides)
    return ExperimentConfig(
        name=name or f"{detector_preset}_{finetune_preset}",
        data=data,
        detector=DetectorConfig(**detector_kwargs),
        tags={
            "detector.preset": detector_preset,
            "finetune.preset": finetune_preset,
            "dataset.name": data.dataset_name,
            "dataset.version": data.dataset_version,
        },
    )


def build_classifier_experiment(
    model_preset: str = "resnet18",
    freeze_mode: str = "full",
    data: Optional[ClassifierDataConfig] = None,
    name: Optional[str] = None,
    imbalance_strategy: str = "sampler_loss",
    selective_aug: bool = True,
    **overrides: Any,
) -> ClassifierExperimentConfig:
    """Собирает конфиг классификатора из пресета архитектуры и режима."""
    if model_preset not in CLASSIFIER_PRESETS:
        raise ValueError(
            f"Неизвестная модель '{model_preset}'. Доступно: {sorted(CLASSIFIER_PRESETS)}"
        )
    if freeze_mode not in CLASSIFIER_FREEZE_MODES:
        raise ValueError(
            f"Неизвестный freeze_mode '{freeze_mode}'. "
            f"Доступно: {list(CLASSIFIER_FREEZE_MODES)}"
        )
    if imbalance_strategy not in CLASSIFIER_IMBALANCE_STRATEGIES:
        raise ValueError(
            f"Неизвестная стратегия дисбаланса '{imbalance_strategy}'. "
            f"Доступно: {list(CLASSIFIER_IMBALANCE_STRATEGIES)}"
        )

    data = data or ClassifierDataConfig()
    model_kwargs = dict(CLASSIFIER_PRESETS[model_preset])
    model_kwargs.pop("note", None)
    finetune_kwargs = dict(CLASSIFIER_FINETUNE_PRESETS[freeze_mode])
    finetune_kwargs.pop("note", None)
    model_kwargs.update(finetune_kwargs)
    model_kwargs.update(overrides)
    model_kwargs["freeze_mode"] = freeze_mode
    model_kwargs["name"] = name or (
        f"{model_preset}__{freeze_mode}__{imbalance_strategy}"
    )
    return ClassifierExperimentConfig(
        name=model_kwargs["name"],
        data=data,
        model=ClassifierConfig(**model_kwargs),
        augment=ClassifierAugmentConfig(selective=selective_aug),
        imbalance=ClassifierImbalanceConfig(strategy=imbalance_strategy),
        tags={
            "classifier.arch": model_preset,
            "classifier.freeze_mode": freeze_mode,
            "classifier.imbalance": imbalance_strategy,
            "classifier.selective_aug": str(selective_aug),
            "dataset.name": data.dataset_name,
            "dataset.version": data.dataset_version,
        },
    )
