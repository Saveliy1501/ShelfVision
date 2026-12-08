"""Инференс: детектор фейсингов -> классификатор брендов."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision import transforms
from torchvision.transforms import InterpolationMode

from .classifier import MEAN, STD, load_classifier

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CYRILLIC_TO_LATIN = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "л": "l", "м": "m",
    "н": "n", "о": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u",
    "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "shch",
    "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
    "А": "A", "Б": "B", "В": "V", "Г": "G", "Д": "D", "Е": "E", "Ё": "E",
    "Ж": "Zh", "З": "Z", "И": "I", "Й": "Y", "К": "K", "Л": "L", "М": "M",
    "Н": "N", "О": "O", "П": "P", "Р": "R", "С": "S", "Т": "T", "У": "U",
    "Ф": "F", "Х": "Kh", "Ц": "Ts", "Ч": "Ch", "Ш": "Sh", "Щ": "Shch",
    "Ъ": "", "Ы": "Y", "Ь": "", "Э": "E", "Ю": "Yu", "Я": "Ya",
}


def transliterate(text: str) -> str:
    return "".join(CYRILLIC_TO_LATIN.get(char, char) for char in str(text))


def dedupe_boxes(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.50,
    containment_threshold: float = 0.60,
) -> np.ndarray:
    """NMS + подавление вложенных боксов.

    Обычный NMS не убирает маленький бокс внутри большого, если их IoU низкий.
    Поэтому дополнительно считаем intersection / min(area): если один бокс
    почти полностью лежит внутри другого, оставляем только более уверенный.
    """
    boxes = np.asarray(boxes, dtype=np.float32)
    scores = np.asarray(scores, dtype=np.float32)
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = np.argsort(scores)[::-1]
    keep: List[int] = []
    for index in order:
        if not keep:
            keep.append(int(index))
            continue
        other = boxes[keep]
        inter_w = np.maximum(0, np.minimum(x2[index], other[:, 2]) - np.maximum(x1[index], other[:, 0]))
        inter_h = np.maximum(0, np.minimum(y2[index], other[:, 3]) - np.maximum(y1[index], other[:, 1]))
        inter = inter_w * inter_h
        union = areas[index] + areas[keep] - inter
        iou = inter / np.maximum(union, 1e-6)
        containment = inter / np.maximum(np.minimum(areas[index], areas[keep]), 1e-6)
        if np.any((iou > iou_threshold) | (containment > containment_threshold)):
            continue
        keep.append(int(index))
    return np.asarray(keep, dtype=np.int64)


class ShelfVisionPipeline:
    def __init__(
        self,
        detector_weights: str | Path,
        classifier_weights: str | Path,
        device: str = "cuda",
        confidence: float = 0.12,
        iou: float = 0.7,
        max_det: int = 300,
        imgsz: int = 640,
        crop_size: int = 512,
        crop_margin: float = 0.10,
        classifier_batch_size: int = 16,
        topk: int = 3,
        brand_confidence: float = 0.20,
        brand_margin: float = 0.001,
        dedupe_iou: float = 0.50,
        containment_threshold: float = 0.60,
    ) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.detector_weights = Path(detector_weights)
        self.classifier_weights = Path(classifier_weights)
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.max_det = int(max_det)
        self.imgsz = int(imgsz)
        self.crop_size = int(crop_size)
        self.crop_margin = float(crop_margin)
        self.classifier_batch_size = int(classifier_batch_size)
        self.topk = int(topk)
        self.brand_confidence = float(brand_confidence)
        self.brand_margin = float(brand_margin)
        self.dedupe_iou = float(dedupe_iou)
        self.containment_threshold = float(containment_threshold)
        self.detector = self._load_detector(self.detector_weights)
        self.classifier, self.class_names, self.classifier_image_size = load_classifier(
            self.classifier_weights, device=str(self.device)
        )
        self.background_class = "Background" if "Background" in self.class_names else None
        self.classifier.eval()
        self.classifier_transform = transforms.Compose(
            [
                transforms.Resize(self.classifier_image_size + 32, interpolation=InterpolationMode.BICUBIC),
                transforms.CenterCrop(self.classifier_image_size),
                transforms.ToTensor(),
                transforms.Normalize(MEAN, STD),
            ]
        )

    @staticmethod
    def _load_detector(weights: Path):
        try:
            from ultralytics import RTDETR, YOLO
        except ImportError as exc:  # pragma: no cover
            raise ImportError("ultralytics не установлен. Установите: pip install ultralytics") from exc
        return RTDETR(str(weights)) if "rtdetr" in weights.name.lower() else YOLO(str(weights))

    @staticmethod
    def _image_from_source(source: str | Path | Image.Image | np.ndarray) -> Image.Image:
        if isinstance(source, Image.Image):
            return source.convert("RGB")
        if isinstance(source, np.ndarray):
            return Image.fromarray(source).convert("RGB")
        return Image.open(source).convert("RGB")

    def _square_crop(self, image: Image.Image, box: Sequence[float]) -> Image.Image:
        width, height = image.size
        x1, y1, x2, y2 = [float(value) for value in box[:4]]
        side = max(x2 - x1, y2 - y1, 1.0) * (1.0 + 2.0 * self.crop_margin)
        center_x, center_y = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        left = max(0, int(round(center_x - side / 2.0)))
        top = max(0, int(round(center_y - side / 2.0)))
        right = min(width, int(round(center_x + side / 2.0)))
        bottom = min(height, int(round(center_y + side / 2.0)))
        if right <= left or bottom <= top:
            return Image.new("RGB", (self.crop_size, self.crop_size), (0, 0, 0))
        crop = image.crop((left, top, right, bottom))
        return ImageOps.pad(crop, (self.crop_size, self.crop_size), method=Image.Resampling.BICUBIC, color=(0, 0, 0))

    def _classify_crops(self, crops: Sequence[Image.Image]) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        with torch.no_grad():
            for start in range(0, len(crops), self.classifier_batch_size):
                batch = crops[start : start + self.classifier_batch_size]
                tensors = torch.stack([self.classifier_transform(image) for image in batch]).to(self.device)
                logits = self.classifier(tensors)
                probabilities = torch.softmax(logits, dim=1)
                values, indices = probabilities.topk(min(self.topk, len(self.class_names)), dim=1)
                for row_values, row_indices in zip(values, indices):
                    top = [
                        {"brand": self.class_names[int(index)], "confidence": float(value)}
                        for value, index in zip(row_values.tolist(), row_indices.tolist())
                    ]
                    results.append({"brand": top[0]["brand"], "confidence": top[0]["confidence"], "topk": top})
        return results

    def predict_image(self, source: str | Path | Image.Image | np.ndarray) -> Dict[str, Any]:
        image = self._image_from_source(source)
        detector_input = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        prediction = self.detector.predict(
            source=detector_input,
            conf=self.confidence,
            iou=self.iou,
            max_det=self.max_det,
            imgsz=self.imgsz,
            verbose=False,
            device=str(self.device),
        )[0]
        boxes = prediction.boxes
        if boxes is None or len(boxes) == 0:
            return {
                "image_size": image.size,
                "detections": [],
                "rejected": [],
                "counts": {},
                "total": 0,
                "rejected_count": 0,
                "dedupe_removed": 0,
            }
        xyxy = boxes.xyxy.detach().cpu().numpy()
        confidences = boxes.conf.detach().cpu().numpy()
        keep = dedupe_boxes(
            xyxy,
            confidences,
            iou_threshold=self.dedupe_iou,
            containment_threshold=self.containment_threshold,
        )
        removed = len(xyxy) - len(keep)
        xyxy = xyxy[keep]
        confidences = confidences[keep]
        classifications = self._classify_crops([self._square_crop(image, box) for box in xyxy])
        detections: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        counts: Counter = Counter()
        for box, detector_conf, classification in zip(xyxy, confidences, classifications):
            top = classification.get("topk") or []
            second = top[1]["confidence"] if len(top) > 1 else 0.0
            margin = float(classification["confidence"]) - float(second)
            reason = None
            if self.background_class and classification["brand"] == self.background_class:
                reason = "background"
            elif classification["confidence"] < self.brand_confidence:
                reason = "low_confidence"
            elif margin < self.brand_margin:
                reason = "low_margin"
            item = {
                "box": [float(value) for value in box.tolist()],
                "detector_confidence": float(detector_conf),
                "margin": margin,
                **classification,
                "accepted": reason is None,
                "reject_reason": reason,
            }
            if reason is None:
                detections.append(item)
                counts[item["brand"]] += 1
            else:
                rejected.append(item)
        return {
            "image_size": image.size,
            "detections": detections,
            "rejected": rejected,
            "counts": dict(counts),
            "total": len(detections),
            "rejected_count": len(rejected),
            "dedupe_removed": removed,
        }

    def predict_paths(self, paths: Iterable[str | Path], recursive: bool = True) -> Dict[str, Any]:
        files: List[Path] = []
        for value in paths:
            path = Path(value)
            if path.is_dir():
                iterator = path.rglob("*") if recursive else path.glob("*")
                files.extend(item for item in iterator if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS)
            elif path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                files.append(path)
        images: List[Dict[str, Any]] = []
        total_counts: Counter = Counter()
        rejected_count = 0
        for path in sorted(files):
            result = self.predict_image(path)
            total_counts.update(result["counts"])
            rejected_count += int(result.get("rejected_count", 0))
            images.append({"path": str(path), **result})
        return {
            "images": images,
            "counts": dict(total_counts),
            "total": int(sum(total_counts.values())),
            "num_images": len(images),
            "rejected_count": rejected_count,
        }

    def visualize(
        self,
        source: str | Path | Image.Image,
        result: Optional[Dict[str, Any]] = None,
        output: Optional[str | Path] = None,
        show_rejected: bool = True,
    ) -> Image.Image:
        image = self._image_from_source(source).copy()
        if result is None:
            result = self.predict_image(image)
        draw = ImageDraw.Draw(image)
        for detection in result.get("detections", []):
            x1, y1, x2, y2 = detection["box"]
            label = f"{transliterate(detection['brand'])} {detection['confidence']:.2f}"
            draw.rectangle([x1, y1, x2, y2], outline=(0, 102, 255), width=3)
            draw.text((x1 + 4, max(0, y1 - 14)), label, fill=(0, 70, 200))
        if show_rejected:
            for detection in result.get("rejected", []):
                x1, y1, x2, y2 = detection["box"]
                reason = detection.get("reject_reason") or "rejected"
                label = f"REJECT {transliterate(detection['brand'])} {detection['confidence']:.2f} ({reason})"
                draw.rectangle([x1, y1, x2, y2], outline=(220, 0, 0), width=3)
                draw.text((x1 + 4, max(0, y1 - 14)), label, fill=(180, 0, 0))
        if output is not None:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            image.save(output)
        return image
