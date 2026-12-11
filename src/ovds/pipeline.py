"""High-level Open-Vocabulary Detection & Segmentation pipeline orchestrator."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from PIL import Image

from ovds.backends import (
    DetectorBackend,
    GroundingDINODetector,
    OWLVitDetector,
    SAMSegmenter,
    SegmenterBackend,
)
from ovds.config import ModelPreset, PipelineConfig
from ovds.postprocess import non_max_suppression, render_overlay
from ovds.prompts import normalize_prompts
from ovds.types import GroundedPrediction


class OpenVocabPipeline:
    """Two-stage grounded detection + promptable segmentation pipeline."""

    def __init__(
        self,
        config: PipelineConfig | None = None,
        detector: DetectorBackend | None = None,
        segmenter: SegmenterBackend | None = None,
    ) -> None:
        self.config = config or PipelineConfig()
        self.detector = detector or self._build_default_detector(self.config)
        self.segmenter = segmenter or SAMSegmenter(
            model_id=self.config.segmenter_model_id,
            device=self.config.device,
        )

    @staticmethod
    def _build_default_detector(config: PipelineConfig) -> DetectorBackend:
        if config.preset == ModelPreset.OWL_VIT_SAM:
            return OWLVitDetector(model_id=config.detector_model_id, device=config.device)
        return GroundingDINODetector(model_id=config.detector_model_id, device=config.device)

    def predict(
        self,
        image: Image.Image | str | Path,
        prompts: str | Iterable[str],
    ) -> tuple[Image.Image, GroundedPrediction]:
        """Run open-vocabulary detection and promptable segmentation on an image."""
        rgb_image = (
            image.convert("RGB")
            if isinstance(image, Image.Image)
            else Image.open(image).convert("RGB")
        )
        normalized = normalize_prompts(prompts)

        raw_detections = self.detector.detect(
            image=rgb_image,
            prompts=normalized,
            box_threshold=self.config.box_threshold,
            text_threshold=self.config.text_threshold,
        )
        filtered = non_max_suppression(
            raw_detections,
            iou_threshold=self.config.nms_iou_threshold,
            min_score=self.config.box_threshold,
        )
        masks = self.segmenter.segment(image=rgb_image, detections=filtered)

        prediction = GroundedPrediction(
            image_width=rgb_image.width,
            image_height=rgb_image.height,
            prompts=normalized,
            detections=tuple(filtered),
            masks=tuple(masks),
        )
        return rgb_image, prediction

    def predict_and_render(
        self,
        image: Image.Image | str | Path,
        prompts: str | Iterable[str],
    ) -> tuple[Image.Image, GroundedPrediction]:
        """Run inference and return an annotated RGB overlay alongside predictions."""
        rgb_image, prediction = self.predict(image=image, prompts=prompts)
        annotated = render_overlay(rgb_image, prediction, alpha=self.config.mask_alpha)
        return annotated, prediction
