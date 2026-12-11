"""Unit and smoke tests for the Open-Vocabulary Detection & Segmentation package."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
for path in (str(ROOT), str(SRC_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from ovds.backends import SyntheticDemoBackend  # noqa: E402
from ovds.config import ModelPreset, PipelineConfig  # noqa: E402
from ovds.pipeline import OpenVocabPipeline  # noqa: E402
from ovds.postprocess import compute_iou, create_synthetic_urban_scene, non_max_suppression  # noqa: E402
from ovds.prompts import format_grounding_caption, normalize_prompts  # noqa: E402
from ovds.types import BoundingBox, DetectionResult  # noqa: E402
from scripts.run_inference import main as cli_main  # noqa: E402


class TestConfigAndPrompts(unittest.TestCase):
    def test_config_validation_rejects_invalid_thresholds(self) -> None:
        with self.assertRaises(ValueError):
            PipelineConfig(box_threshold=0.0)
        with self.assertRaises(ValueError):
            PipelineConfig(nms_iou_threshold=1.5)

    def test_preset_construction_switches_detector(self) -> None:
        cfg = PipelineConfig.from_preset(ModelPreset.OWL_VIT_SAM, box_threshold=0.22)
        self.assertEqual(cfg.detector_model_id, "google/owlvit-base-patch32")
        self.assertEqual(cfg.box_threshold, 0.22)

    def test_prompt_normalization_deduplicates_and_formats(self) -> None:
        prompts = normalize_prompts(" Sports Car , person in hoodie., sports car ")
        self.assertEqual(prompts, ("sports car", "person in hoodie"))
        self.assertEqual(format_grounding_caption(prompts), "sports car . person in hoodie .")

    def test_empty_prompts_raise(self) -> None:
        with self.assertRaises(ValueError):
            normalize_prompts("  , .  ")


class TestGeometryAndNMS(unittest.TestCase):
    def test_compute_iou_matches_expected_ratio(self) -> None:
        a = BoundingBox(0, 0, 10, 10)
        b = BoundingBox(5, 0, 15, 10)
        self.assertAlmostEqual(compute_iou(a, b), 50.0 / 150.0, places=5)

    def test_nms_suppresses_same_class_overlap_but_keeps_distinct_classes(self) -> None:
        dets = [
            DetectionResult("sports car", 0.91, BoundingBox(10, 10, 110, 110)),
            DetectionResult("sports car", 0.72, BoundingBox(14, 12, 108, 109)),
            DetectionResult("person in hoodie", 0.85, BoundingBox(12, 12, 110, 110)),
        ]
        kept = non_max_suppression(dets, iou_threshold=0.50, min_score=0.30)
        self.assertEqual(len(kept), 2)
        self.assertEqual([d.label for d in kept], ["sports car", "person in hoodie"])


class TestPipelineAndCLI(unittest.TestCase):
    def test_pipeline_predict_and_render(self) -> None:
        backend = SyntheticDemoBackend()
        pipeline = OpenVocabPipeline(detector=backend, segmenter=backend)
        scene = create_synthetic_urban_scene(640, 360)

        annotated, prediction = pipeline.predict_and_render(
            scene, "sports car, person in hoodie, traffic light"
        )
        self.assertIsInstance(annotated, Image.Image)
        self.assertEqual(annotated.size, (640, 360))
        self.assertEqual(len(prediction.detections), 3)
        self.assertEqual(len(prediction.masks), 3)
        payload = prediction.to_dict()
        self.assertEqual(payload["count"], 3)
        self.assertGreater(payload["predictions"][0]["mask_area_px"], 0)

    def test_cli_demo_writes_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_img = Path(tmp) / "out.png"
            out_json = Path(tmp) / "out.json"
            exit_code = cli_main(
                [
                    "--demo",
                    "--prompts",
                    "sports car, person in hoodie",
                    "--output-image",
                    str(out_img),
                    "--output-json",
                    str(out_json),
                ]
            )
            self.assertEqual(exit_code, 0)
            self.assertTrue(out_img.exists())
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["count"], 2)


if __name__ == "__main__":
    unittest.main()
