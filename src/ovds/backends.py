"""Detector and segmenter backend protocols and HuggingFace implementations."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np
from PIL import Image

from ovds.prompts import format_grounding_caption
from ovds.types import BoundingBox, DetectionResult, SegmentationResult


class DetectorBackend(Protocol):
    """Protocol for open-vocabulary text-conditioned object detectors."""

    def detect(
        self,
        image: Image.Image,
        prompts: tuple[str, ...],
        box_threshold: float,
        text_threshold: float,
    ) -> list[DetectionResult]:
        """Return candidate bounding boxes matching the text prompts."""


class SegmenterBackend(Protocol):
    """Protocol for box-prompted instance segmentation models."""

    def segment(
        self,
        image: Image.Image,
        detections: Sequence[DetectionResult],
    ) -> list[SegmentationResult]:
        """Produce one pixel mask per grounded bounding box."""


def resolve_device(device: str) -> str:
    """Resolve 'auto' to CUDA if available, otherwise CPU."""
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class GroundingDINODetector:
    """Open-set detector backed by HuggingFace Grounding DINO."""

    def __init__(self, model_id: str = "IDEA-Research/grounding-dino-tiny", device: str = "auto") -> None:
        self.model_id = model_id
        self.device = resolve_device(device)
        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self._processor = AutoProcessor.from_pretrained(self.model_id)
        self._model = AutoModelForZeroShotObjectDetection.from_pretrained(self.model_id).to(
            self.device
        )
        self._model.eval()

    def detect(
        self,
        image: Image.Image,
        prompts: tuple[str, ...],
        box_threshold: float,
        text_threshold: float,
    ) -> list[DetectionResult]:
        import torch

        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        caption = format_grounding_caption(prompts)
        inputs = self._processor(images=image, text=caption, return_tensors="pt").to(self.device)
        with torch.no_grad():
            outputs = self._model(**inputs)

        target_sizes = [(image.height, image.width)]
        results = self._processor.post_process_grounded_object_detection(
            outputs,
            inputs.input_ids,
            threshold=box_threshold,
            text_threshold=text_threshold,
            target_sizes=target_sizes,
        )[0]

        parsed: list[DetectionResult] = []
        labels = results.get("text_labels") or results.get("labels", [])
        for box_tensor, score_tensor, label in zip(
            results["boxes"], results["scores"], labels
        ):
            x1, y1, x2, y2 = [float(v) for v in box_tensor.tolist()]
            parsed.append(
                DetectionResult(
                    label=str(label).strip().lower(),
                    score=float(score_tensor.item()),
                    box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                )
            )
        return parsed


class OWLVitDetector:
    """Open-vocabulary detector backed by HuggingFace OWL-ViT."""

    def __init__(self, model_id: str = "google/owlvit-base-patch32", device: str = "auto") -> None:
        self.model_id = model_id
        self.device = resolve_device(device)
        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import OwlViTForObjectDetection, OwlViTProcessor

        self._processor = OwlViTProcessor.from_pretrained(self.model_id)
        self._model = OwlViTForObjectDetection.from_pretrained(self.model_id).to(self.device)
        self._model.eval()

    def detect(
        self,
        image: Image.Image,
        prompts: tuple[str, ...],
        box_threshold: float,
        text_threshold: float,
    ) -> list[DetectionResult]:
        del text_threshold
        import torch

        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        inputs = self._processor(text=[list(prompts)], images=image, return_tensors="pt").to(
            self.device
        )
        with torch.no_grad():
            outputs = self._model(**inputs)

        target_sizes = torch.tensor([[image.height, image.width]], device=self.device)
        results = self._processor.post_process_object_detection(
            outputs=outputs, threshold=box_threshold, target_sizes=target_sizes
        )[0]

        parsed: list[DetectionResult] = []
        for box_tensor, score_tensor, label_idx in zip(
            results["boxes"], results["scores"], results["labels"]
        ):
            x1, y1, x2, y2 = [float(v) for v in box_tensor.tolist()]
            label_name = prompts[int(label_idx.item())]
            parsed.append(
                DetectionResult(
                    label=label_name,
                    score=float(score_tensor.item()),
                    box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                )
            )
        return parsed


class SAMSegmenter:
    """Promptable mask decoder backed by Meta Segment Anything (SAM)."""

    def __init__(self, model_id: str = "facebook/sam-vit-base", device: str = "auto") -> None:
        self.model_id = model_id
        self.device = resolve_device(device)
        self._processor = None
        self._model = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        from transformers import SamModel, SamProcessor

        self._processor = SamProcessor.from_pretrained(self.model_id)
        self._model = SamModel.from_pretrained(self.model_id).to(self.device)
        self._model.eval()

    def segment(
        self,
        image: Image.Image,
        detections: Sequence[DetectionResult],
    ) -> list[SegmentationResult]:
        if not detections:
            return []

        import torch

        self._ensure_loaded()
        assert self._processor is not None and self._model is not None

        input_boxes = [[det.box.to_xyxy() for det in detections]]
        inputs = self._processor(image, input_boxes=input_boxes, return_tensors="pt").to(
            self.device
        )
        with torch.no_grad():
            outputs = self._model(**inputs)

        masks = self._processor.image_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"].cpu(),
            inputs["reshaped_input_sizes"].cpu(),
        )[0]
        iou_scores = outputs.iou_scores.cpu().numpy()[0]

        results: list[SegmentationResult] = []
        for idx in range(len(detections)):
            best_mask_idx = int(np.argmax(iou_scores[idx]))
            binary_mask = masks[idx, best_mask_idx].numpy() > 0
            results.append(
                SegmentationResult(
                    mask=binary_mask.astype(np.bool_),
                    iou_score=float(iou_scores[idx, best_mask_idx]),
                )
            )
        return results


class SyntheticDemoBackend:
    """Offline deterministic backend for --demo pipeline smoke checks without weights."""

    def detect(
        self,
        image: Image.Image,
        prompts: tuple[str, ...],
        box_threshold: float,
        text_threshold: float,
    ) -> list[DetectionResult]:
        del text_threshold
        w, h = image.size
        slots = (
            ("sports car", 0.92, BoundingBox(0.56 * w, 0.54 * h, 0.86 * w, 0.89 * h)),
            ("person in hoodie", 0.88, BoundingBox(0.16 * w, 0.48 * h, 0.25 * w, 0.89 * h)),
            ("traffic light", 0.81, BoundingBox(0.42 * w, 0.24 * h, 0.47 * w, 0.40 * h)),
        )
        candidates: list[DetectionResult] = []
        for idx, prompt in enumerate(prompts):
            if idx >= len(slots):
                break
            _, score, box = slots[idx]
            if score >= box_threshold:
                candidates.append(DetectionResult(label=prompt, score=score, box=box))
        return candidates

    def segment(
        self,
        image: Image.Image,
        detections: Sequence[DetectionResult],
    ) -> list[SegmentationResult]:
        w, h = image.size
        masks: list[SegmentationResult] = []
        yy, xx = np.ogrid[:h, :w]
        for det in detections:
            cx = 0.5 * (det.box.x1 + det.box.x2)
            cy = 0.5 * (det.box.y1 + det.box.y2)
            rx = max(1.0, 0.46 * det.box.width)
            ry = max(1.0, 0.46 * det.box.height)
            ellipse_mask = (((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2) <= 1.0
            masks.append(SegmentationResult(mask=ellipse_mask, iou_score=0.94))
        return masks
