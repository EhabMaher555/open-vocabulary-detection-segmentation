"""Open-Vocabulary Detection & Segmentation (OVDS) package."""

from ovds.config import ModelPreset, PipelineConfig
from ovds.pipeline import OpenVocabPipeline
from ovds.types import (
    BoundingBox,
    DetectionResult,
    GroundedPrediction,
    SegmentationResult,
)

__all__ = [
    "BoundingBox",
    "DetectionResult",
    "GroundedPrediction",
    "ModelPreset",
    "OpenVocabPipeline",
    "PipelineConfig",
    "SegmentationResult",
]
