# Open-Vocabulary Detection & Segmentation (`ovds`)

Clean, modular Python implementation combining **open-vocabulary object detection** (**Grounding DINO** or **OWL-ViT**) with **promptable pixel segmentation** (**SAM — Segment Anything Model**), paired with an interactive 10-slide Computer Vision research presentation.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/EhabMaher555/open-vocabulary-detection-segmentation/blob/main/notebooks/open_vocabulary_demo.ipynb)

## Architecture

```text
Text Prompts ("sports car, person in hoodie, traffic light")
      │
      ▼
[ DetectorBackend ]  ──► Grounding DINO / OWL-ViT ──► Candidate Boxes + Scores
      │
      ▼
[ non_max_suppression ] ─────────────────────────────► Filtered Grounded Boxes
      │
      ▼
[ SegmenterBackend ] ──► Segment Anything (SAM) ─────► Binary Pixel Masks
      │
      ▼
[ render_overlay ] ──────────────────────────────────► Annotated RGB + JSON Report
```

## Project Structure

```text
open-vocabulary-detection-segmentation/
├── index.html                        # Self-contained interactive 10-slide research presentation
├── pyproject.toml
├── requirements.txt
├── src/ovds/
│   ├── config.py                     # Immutable PipelineConfig & ModelPreset
│   ├── types.py                      # Typed BoundingBox, DetectionResult, GroundedPrediction
│   ├── prompts.py                    # Prompt normalization & caption formatting
│   ├── postprocess.py                # IoU, class-aware NMS, Pillow mask/box overlay
│   ├── backends.py                   # DetectorBackend / SegmenterBackend protocols & HF models
│   └── pipeline.py                   # OpenVocabPipeline orchestrator
├── scripts/
│   └── run_inference.py              # CLI runner (--image or --demo)
├── notebooks/
│   └── open_vocabulary_demo.ipynb    # Google Colab / Jupyter interactive notebook
└── tests/
    └── test_ovds.py                  # Unit & smoke tests
```

## Quickstart

```bash
git clone https://github.com/EhabMaher555/open-vocabulary-detection-segmentation.git
cd open-vocabulary-detection-segmentation
pip install -r requirements.txt

# Run on your own image
python scripts/run_inference.py \
  --image path/to/street.jpg \
  --prompts "sports car, person in hoodie, traffic light, skyscraper"

# Or run the zero-weight offline pipeline smoke demo
python scripts/run_inference.py --demo
```

## Run Tests

```bash
python -m unittest discover -s tests -v
```

## Published Benchmark Context

| Model | Benchmark | Reported Metric |
| :--- | :--- | :--- |
| **Grounding DINO** (Liu et al., ECCV 2024) | COCO Zero-Shot / ODinW | **52.5 AP** / **26.1 mAP** |
| **Grounded-SAM** (Ren et al., 2024) | SegInW (25 datasets) | **48.7 mAP** (**49.6** w/ HQ-SAM) |
| **OWL-ViT** (ViT-L/14, Minderer et al., ECCV 2022) | LVIS Overall / Rare | **34.6 AP** / **31.2 AP_rare** |
| **ViLD-ens** (EfficientNet-b7, Gu et al., ICLR 2022) | LVIS Overall / Rare | **29.3 AP** / **26.3 AP_rare** |

## Interactive Presentation

Open [`index.html`](index.html) directly in any modern browser (fully self-contained, zero external dependencies, Day/Night dynamic urban scenes, keyboard & touch navigation).
