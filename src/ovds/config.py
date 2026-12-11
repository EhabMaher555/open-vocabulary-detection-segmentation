"""Configuration models and presets for the OVDS pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ModelPreset(str, Enum):
    """Supported open-vocabulary detection and segmentation model pairs."""

    GROUNDING_DINO_SAM = "grounding-dino-sam"
    OWL_VIT_SAM = "owlvit-sam"


@dataclass(frozen=True)
class PipelineConfig:
    """Immutable configuration controlling thresholds, models, and runtime device."""

    preset: ModelPreset = ModelPreset.GROUNDING_DINO_SAM
    detector_model_id: str = "IDEA-Research/grounding-dino-tiny"
    segmenter_model_id: str = "facebook/sam-vit-base"
    box_threshold: float = 0.30
    text_threshold: float = 0.25
    nms_iou_threshold: float = 0.50
    mask_alpha: float = 0.42
    device: str = "auto"

    def __post_init__(self) -> None:
        if not 0.0 < self.box_threshold <= 1.0:
            raise ValueError(f"box_threshold must be in (0, 1], got {self.box_threshold}")
        if not 0.0 < self.text_threshold <= 1.0:
            raise ValueError(f"text_threshold must be in (0, 1], got {self.text_threshold}")
        if not 0.0 < self.nms_iou_threshold <= 1.0:
            raise ValueError(
                f"nms_iou_threshold must be in (0, 1], got {self.nms_iou_threshold}"
            )
        if not 0.0 <= self.mask_alpha <= 1.0:
            raise ValueError(f"mask_alpha must be in [0, 1], got {self.mask_alpha}")

    @classmethod
    def from_preset(cls, preset: ModelPreset, **overrides: object) -> PipelineConfig:
        """Construct a validated configuration from a named model preset."""
        if preset == ModelPreset.OWL_VIT_SAM:
            defaults: dict[str, object] = {
                "preset": preset,
                "detector_model_id": "google/owlvit-base-patch32",
                "segmenter_model_id": "facebook/sam-vit-base",
            }
        else:
            defaults = {
                "preset": preset,
                "detector_model_id": "IDEA-Research/grounding-dino-tiny",
                "segmenter_model_id": "facebook/sam-vit-base",
            }
        defaults.update(overrides)
        return cls(**defaults)  # type: ignore[arg-type]
