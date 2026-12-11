"""Typed domain models for open-vocabulary detections and segmentation masks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class BoundingBox:
    """Axis-aligned bounding box in pixel coordinates (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(f"Invalid bounding box coordinates: {self}")

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height

    def to_xyxy(self) -> list[float]:
        return [round(self.x1, 2), round(self.y1, 2), round(self.x2, 2), round(self.y2, 2)]


@dataclass(frozen=True)
class DetectionResult:
    """Single open-vocabulary object detection output."""

    label: str
    score: float
    box: BoundingBox

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "score": round(float(self.score), 4),
            "box_xyxy": self.box.to_xyxy(),
        }


@dataclass(frozen=True)
class SegmentationResult:
    """Binary pixel mask and quality score produced for a grounded box prompt."""

    mask: NDArray[np.bool_]
    iou_score: float

    @property
    def pixel_area(self) -> int:
        return int(np.count_nonzero(self.mask))


@dataclass(frozen=True)
class GroundedPrediction:
    """Combined detection + promptable segmentation output for an image."""

    image_width: int
    image_height: int
    prompts: tuple[str, ...]
    detections: tuple[DetectionResult, ...] = field(default_factory=tuple)
    masks: tuple[SegmentationResult, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        for idx, det in enumerate(self.detections):
            record = det.to_dict()
            if idx < len(self.masks):
                record["mask_area_px"] = self.masks[idx].pixel_area
                record["mask_iou_score"] = round(float(self.masks[idx].iou_score), 4)
            items.append(record)
        return {
            "image_size": {"width": self.image_width, "height": self.image_height},
            "prompts": list(self.prompts),
            "count": len(items),
            "predictions": items,
        }
