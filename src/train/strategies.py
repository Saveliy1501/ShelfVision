"""Стратегии дообучения трансформерных детекторов.

Работает по именам параметров, поэтому не зависит от конкретной архитектуры
(DETR / Deformable DETR / RT-DETR в transformers называются одинаково):
* ``model.backbone.*``
* ``model.input_projection.*``
* ``model.encoder.*`` / ``model.transformer.encoder.*``
* ``model.decoder.*`` / ``model.transformer.decoder.*``
* ``class_labels_classifier.*`` / ``bbox_predictor.*``

Стратегии (что именно замораживаем):
* ``none``         — ничего (full fine-tune);
* ``backbone``     — только backbone;
* ``encoder``      — backbone + encoder;
* ``decoder_only`` — алиас ``encoder``: обучаются decoder и голова;
* ``decoder``      — backbone + encoder + decoder (обучается только голова);
* ``heads``        — алиас ``decoder``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

HEAD_PREFIXES = ("class_labels_classifier", "bbox_predictor")
BACKBONE_PREFIXES = ("model.backbone",)
ENCODER_PREFIXES = (
    "model.encoder",
    "model.input_projection",
    "model.transformer.encoder",
)
DECODER_PREFIXES = (
    "model.decoder",
    "model.transformer.decoder",
)

STRATEGIES = ("none", "backbone", "encoder", "decoder_only", "decoder", "heads")

# Постепенное размораживание: head -> decoder+head -> encoder+decoder+head -> all
GRADUAL_STAGE_TO_STRATEGY = {
    0: "decoder",
    1: "encoder",
    2: "backbone",
    3: "none",
}


def _is_head(name: str) -> bool:
    return any(prefix in name for prefix in HEAD_PREFIXES)


def _frozen_prefixes(strategy: str) -> Tuple[str, ...]:
    strategy = strategy.lower()
    if strategy not in STRATEGIES:
        raise ValueError(f"Неизвестная стратегия '{strategy}'. Доступно: {STRATEGIES}")
    if strategy == "none":
        return ()
    if strategy in {"decoder", "heads"}:
        return BACKBONE_PREFIXES + ENCODER_PREFIXES + DECODER_PREFIXES
    if strategy in {"encoder", "decoder_only"}:
        return BACKBONE_PREFIXES + ENCODER_PREFIXES
    return BACKBONE_PREFIXES  # backbone


def apply_freeze_strategy(model: Any, strategy: str = "none") -> Dict[str, int]:
    """Выставляет requires_grad согласно стратегии. Возвращает счётчики."""
    if strategy.lower() not in STRATEGIES:
        raise ValueError(f"Неизвестная стратегия '{strategy}'. Доступно: {STRATEGIES}")

    frozen_prefixes = _frozen_prefixes(strategy)
    trainable = 0
    frozen = 0
    heads_only = strategy.lower() in {"decoder", "heads"}
    for name, param in model.named_parameters():
        if heads_only or (strategy.lower() != "none" and _is_head(name)):
            # в режиме decoder/heads обучается только голова
            keep = _is_head(name)
        elif strategy.lower() == "none":
            keep = True
        else:
            keep = not name.startswith(frozen_prefixes)
        param.requires_grad = bool(keep)
        if keep:
            trainable += 1
        else:
            frozen += 1
    return {"trainable_tensors": trainable, "frozen_tensors": frozen}


def apply_gradual_unfreeze(model: Any, stage: int) -> Dict[str, int]:
    """Размораживает модель по стадиям 0..3 (см. GRADUAL_STAGE_TO_STRATEGY)."""
    if stage not in GRADUAL_STAGE_TO_STRATEGY:
        raise ValueError(f"stage должен быть в {sorted(GRADUAL_STAGE_TO_STRATEGY)}")
    return apply_freeze_strategy(model, GRADUAL_STAGE_TO_STRATEGY[stage])


def unfreeze_heads(model: Any) -> int:
    """Делает обучаемыми головы классификатора/боксов (важно после LoRA)."""
    count = 0
    for name, param in model.named_parameters():
        if _is_head(name):
            param.requires_grad = True
            count += 1
    return count


def count_trainable_params(model: Any) -> Dict[str, float]:
    trainable = sum(p.numel() for p in model.parameters() if getattr(p, "requires_grad", False))
    total = sum(p.numel() for p in model.parameters())
    return {
        "trainable": float(trainable),
        "total": float(total),
        "trainable_pct": (100.0 * trainable / total) if total else 0.0,
    }


def build_param_groups(
    model: Any,
    base_lr: float,
    head_lr_mult: float = 5.0,
    weight_decay: float = 1e-4,
    no_decay_keywords: Sequence[str] = ("bias", "norm"),
) -> List[Dict[str, Any]]:
    """Дискриминативный LR: голова учится быстрее, bias/norm без weight decay."""
    groups: Dict[Tuple[float, float], List[Any]] = {}
    for name, param in model.named_parameters():
        if not getattr(param, "requires_grad", False):
            continue
        lr = base_lr * head_lr_mult if _is_head(name) else base_lr
        no_decay = any(keyword.lower() in name.lower() for keyword in no_decay_keywords)
        wd = 0.0 if no_decay else weight_decay
        key = (round(float(lr), 12), round(float(wd), 12))
        groups.setdefault(key, []).append(param)

    return [
        {"params": params, "lr": lr, "weight_decay": wd}
        for (lr, wd), params in groups.items()
    ]


def apply_lora(
    model: Any,
    r: int = 8,
    alpha: int = 16,
    dropout: float = 0.05,
    target_modules: Optional[Sequence[str]] = None,
    verbose: bool = True,
) -> Any:
    """Оборачивает модель в PEFT/LoRA.

    В transformers 5.x у DETR проекции внимания называются
    q_proj/k_proj/v_proj/o_proj. Для старых версий с in_proj_weight
    используйте freeze-стратегии.
    """
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:  # pragma: no cover - зависит от окружения
        raise ImportError(
            "peft не установлен. Установите: pip install peft"
        ) from exc

    targets = list(target_modules or ["q_proj", "k_proj", "v_proj", "o_proj"])
    config = LoraConfig(
        r=int(r),
        lora_alpha=int(alpha),
        lora_dropout=float(dropout),
        target_modules=targets,
        bias="none",
    )
    try:
        peft_model = get_peft_model(model, config)
    except ValueError as exc:
        raise ValueError(
            "Не удалось применить LoRA к указанным target_modules="
            f"{targets}. Для классического DETR используйте freeze-стратегии "
            "или задайте другие target_modules."
        ) from exc
    if verbose and hasattr(peft_model, "print_trainable_parameters"):
        peft_model.print_trainable_parameters()
    return peft_model
