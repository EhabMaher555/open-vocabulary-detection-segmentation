"""Geometry filtering, NMS deduplication, and visualization utilities."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from ovds.types import BoundingBox, DetectionResult, GroundedPrediction

PALETTE: tuple[tuple[int, int, int], ...] = (
    (0, 240, 255),
    (255, 62, 165),
    (255, 190, 60),
    (68, 255, 154),
    (168, 118, 255),
    (255, 105, 80),
)


def compute_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    """Compute Intersection-over-Union between two axis-aligned bounding boxes."""
    inter_x1 = max(box_a.x1, box_b.x1)
    inter_y1 = max(box_a.y1, box_b.y1)
    inter_x2 = min(box_a.x2, box_b.x2)
    inter_y2 = min(box_a.y2, box_b.y2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    union_area = box_a.area + box_b.area - inter_area
    return inter_area / union_area if union_area > 0.0 else 0.0


def non_max_suppression(
    detections: Sequence[DetectionResult],
    iou_threshold: float = 0.50,
    min_score: float = 0.0,
) -> list[DetectionResult]:
    """Filter low-confidence boxes and suppress overlapping detections per class."""
    candidates = [d for d in detections if d.score >= min_score]
    candidates.sort(key=lambda item: item.score, reverse=True)

    kept: list[DetectionResult] = []
    for candidate in candidates:
        overlaps_same_class = any(
            existing.label == candidate.label
            and compute_iou(existing.box, candidate.box) >= iou_threshold
            for existing in kept
        )
        if not overlaps_same_class:
            kept.append(candidate)
    return kept


def render_overlay(
    image: Image.Image,
    prediction: GroundedPrediction,
    alpha: float = 0.42,
) -> Image.Image:
    """Render translucent segmentation masks and labeled boxes onto an RGB copy."""
    base = image.convert("RGBA")
    canvas_arr = np.array(base, dtype=np.float32)

    for idx, mask_res in enumerate(prediction.masks):
        if mask_res.mask.shape[:2] != (base.height, base.width):
            continue
        color = np.array(PALETTE[idx % len(PALETTE)], dtype=np.float32)
        region = mask_res.mask
        canvas_arr[region, :3] = (
            (1.0 - alpha) * canvas_arr[region, :3] + alpha * color
        )

    blended = Image.fromarray(np.clip(canvas_arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(blended)

    for idx, det in enumerate(prediction.detections):
        color = PALETTE[idx % len(PALETTE)]
        box = det.box
        draw.rectangle([box.x1, box.y1, box.x2, box.y2], outline=(*color, 255), width=3)
        caption = f"{det.label} {det.score:.2f}"
        text_box = draw.textbbox((box.x1, max(0.0, box.y1 - 18)), caption)
        pad_box = (text_box[0] - 4, text_box[1] - 2, text_box[2] + 4, text_box[3] + 2)
        draw.rectangle(pad_box, fill=(14, 18, 28, 220))
        draw.text((box.x1, max(0.0, box.y1 - 18)), caption, fill=(255, 255, 255, 255))

    return blended.convert("RGB")


def create_synthetic_urban_scene(width: int = 960, height: int = 540) -> Image.Image:
    """Generate a lightweight synthetic urban street image for offline smoke demos."""
    img = Image.new("RGB", (width, height), (28, 38, 62))
    draw = ImageDraw.Draw(img)

    # Golden-hour gradient horizon & asphalt road
    for y in range(int(height * 0.62)):
        t = y / max(1, int(height * 0.62))
        r = int(28 + 190 * (t**1.6))
        g = int(42 + 110 * (t**1.4))
        b = int(84 + 45 * (1 - t))
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    draw.rectangle([0, int(height * 0.62), width, height], fill=(32, 34, 42))
    # Skyscrapers
    for x, w, top in [(40, 110, 90), (170, 95, 130), (650, 130, 80), (800, 115, 115)]:
        draw.rectangle([x, top, x + w, int(height * 0.62)], fill=(20, 26, 40))
    # Parked sports car silhouette (bottom right)
    draw.rounded_rectangle([540, 340, 820, 445], radius=22, fill=(220, 92, 36))
    draw.polygon([(590, 340), (645, 295), (750, 295), (795, 340)], fill=(36, 44, 58))
    draw.ellipse([575, 420, 635, 480], fill=(18, 18, 22))
    draw.ellipse([735, 420, 795, 480], fill=(18, 18, 22))
    # Pedestrian in hoodie (left sidewalk)
    draw.ellipse([175, 265, 215, 305], fill=(210, 175, 145))
    draw.rounded_rectangle([162, 305, 228, 405], radius=14, fill=(45, 70, 95))
    draw.rectangle([172, 405, 192, 475], fill=(35, 42, 60))
    draw.rectangle([200, 405, 220, 475], fill=(35, 42, 60))
    # Traffic light pole
    draw.rectangle([420, 190, 434, 340], fill=(55, 60, 70))
    draw.rounded_rectangle([408, 135, 446, 205], radius=8, fill=(25, 28, 34))
    draw.ellipse([419, 145, 435, 161], fill=(255, 70, 70))
    draw.ellipse([419, 165, 435, 181], fill=(255, 195, 40))
    draw.ellipse([419, 185, 435, 201], fill=(50, 230, 130))
    return img
