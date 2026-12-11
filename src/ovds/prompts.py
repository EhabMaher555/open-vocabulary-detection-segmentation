"""Prompt normalization and canonical urban open-vocabulary prompt presets."""

from __future__ import annotations

from typing import Iterable

URBAN_OPEN_VOCAB_PRESET: tuple[str, ...] = (
    "person in hoodie",
    "sports car",
    "traffic light",
    "street lamp",
    "skyscraper",
    "crosswalk",
)


def normalize_prompts(prompts: str | Iterable[str]) -> tuple[str, ...]:
    """Parse comma-separated or iterable text queries into unique lowercase labels."""
    raw_items = prompts.split(",") if isinstance(prompts, str) else list(prompts)
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        token = " ".join(item.strip().lower().split()).rstrip(".")
        if token and token not in seen:
            seen.add(token)
            cleaned.append(token)
    if not cleaned:
        raise ValueError("At least one non-empty text prompt must be provided.")
    return tuple(cleaned)


def format_grounding_caption(prompts: tuple[str, ...]) -> str:
    """Format class names into Grounding DINO period-delimited caption syntax."""
    return " . ".join(prompts) + " ."
