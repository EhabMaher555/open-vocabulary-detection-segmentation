"""CLI runner for Open-Vocabulary Object Detection and Segmentation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ovds.backends import SyntheticDemoBackend  # noqa: E402
from ovds.config import ModelPreset, PipelineConfig  # noqa: E402
from ovds.pipeline import OpenVocabPipeline  # noqa: E402
from ovds.postprocess import create_synthetic_urban_scene  # noqa: E402
from ovds.prompts import URBAN_OPEN_VOCAB_PRESET  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Open-Vocabulary Detection + Segmentation on any image."
    )
    parser.add_argument("--image", type=Path, help="Path to an input image.")
    parser.add_argument(
        "--prompts",
        type=str,
        default=", ".join(URBAN_OPEN_VOCAB_PRESET),
        help="Comma-separated arbitrary text queries.",
    )
    parser.add_argument(
        "--preset",
        choices=[p.value for p in ModelPreset],
        default=ModelPreset.GROUNDING_DINO_SAM.value,
        help="Model preset pair.",
    )
    parser.add_argument("--box-threshold", type=float, default=0.30)
    parser.add_argument("--nms-threshold", type=float, default=0.50)
    parser.add_argument("--output-image", type=Path, default=Path("outputs/annotated.png"))
    parser.add_argument("--output-json", type=Path, default=Path("outputs/predictions.json"))
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run offline synthetic urban demo without downloading model weights.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = PipelineConfig.from_preset(
        ModelPreset(args.preset),
        box_threshold=args.box_threshold,
        nms_iou_threshold=args.nms_threshold,
    )

    if args.demo:
        backend = SyntheticDemoBackend()
        pipeline = OpenVocabPipeline(config=config, detector=backend, segmenter=backend)
        source_image = create_synthetic_urban_scene()
    else:
        if args.image is None:
            raise SystemExit("Either --image PATH or --demo must be supplied.")
        pipeline = OpenVocabPipeline(config=config)
        source_image = args.image

    annotated, prediction = pipeline.predict_and_render(source_image, args.prompts)

    args.output_image.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    annotated.save(args.output_image)
    args.output_json.write_text(json.dumps(prediction.to_dict(), indent=2), encoding="utf-8")

    print(f"Detected {len(prediction.detections)} objects -> {args.output_image}")
    print(json.dumps(prediction.to_dict(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
