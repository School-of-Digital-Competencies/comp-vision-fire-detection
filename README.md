# Fire / Smoke Detection — Computer Vision Course Project

A production-flavoured starter template that detects fire and smoke in a
single image via a classical CV pipeline behind a FastAPI service. The
architecture deliberately makes every pipeline stage swappable so future
work (deep models, video, temporal voting) drops in without touching the
rest of the system.

## Pipeline

```
image → enhance → segment → clean → detect → decision
```

| Stage    | What it does                                     | Default implementation                                  |
|----------|--------------------------------------------------|----------------------------------------------------------|
| Enhance  | Improve image quality                             | Gaussian blur → CLAHE (L-channel)                       |
| Segment  | Extract fire / smoke candidate regions            | HSV thresholds (fire: orange/red/yellow; smoke: low-S)  |
| Clean    | Remove noise from the masks                       | Morphological open + close + connected-component filter |
| Detect   | Convert masks to bounding boxes + confidences     | Contour analysis + heuristic scoring                    |
| Decision | Aggregate detections into a single risk verdict   | Rule-based thresholds (`none`/`low`/`medium`/`high`)    |

See [`docs/architecture.md`](docs/architecture.md) for the extension
cheatsheet — how to add a new enhancer, segmenter, detector, or decision
maker.

## Project layout

```
app/
  api/             FastAPI server + routes (/health, /detect)
  config/          Pydantic Settings + config.yaml (HSV ranges, kernels, thresholds)
  core/            logging, exceptions
  pipeline/
    enhance/       EnhancerBase + Gaussian / CLAHE / Gamma / Composite
    segment/       SegmenterBase + HSV fire / HSV smoke
    clean/         CleanerBase + MorphologyCleaner
    detect/        DetectorBase + ContourDetector / FireDetector / SmokeDetector
    decision/      DecisionMakerBase + RuleBasedDecisionMaker
    orchestrator.py
  schemas/         Pydantic models (Detection, Decision, DetectResponse, …)
  services/        image_io, artifact_writer
  utils/           visualization, timing
  video/           Scaffold-only (frame extractor, temporal analysis, motion)
ui/                Streamlit demo (decoupled from the API)
tests/             pytest smoke tests for every stage + the API
scripts/run_sample.py    CLI to run the pipeline without the server
docs/architecture.md     Extension cheatsheet
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Run the API

```bash
uvicorn main:app --reload
# → http://localhost:8000/docs  (Swagger UI)
# → http://localhost:8000/health  → {"status":"ok"}
```

### 2. Hit `/detect`

```bash
curl -s -F "file=@datasets/samples/your_image.jpg" \
     http://localhost:8000/detect | jq
```

Example response:

```json
{
  "success": true,
  "run_id": "run_20260528T193045Z_a1b2c3",
  "decision": {
    "fire_detected": true,
    "smoke_detected": false,
    "risk_level": "high",
    "confidence": 0.81
  },
  "detections": [
    {
      "label": "fire",
      "bbox": {"x": 142, "y": 98, "w": 64, "h": 71},
      "area": 3812,
      "confidence": 0.81
    }
  ],
  "artifacts": {
    "original": "/static/run_20260528T193045Z_a1b2c3/original.jpg",
    "enhanced": "/static/run_20260528T193045Z_a1b2c3/enhanced.jpg",
    "fire_mask": "/static/run_20260528T193045Z_a1b2c3/fire_mask.png",
    "smoke_mask": "/static/run_20260528T193045Z_a1b2c3/smoke_mask.png",
    "cleaned_fire_mask": "/static/run_20260528T193045Z_a1b2c3/cleaned_fire_mask.png",
    "cleaned_smoke_mask": "/static/run_20260528T193045Z_a1b2c3/cleaned_smoke_mask.png",
    "detection_visualization": "/static/run_20260528T193045Z_a1b2c3/detections.jpg",
    "result_json": "/static/run_20260528T193045Z_a1b2c3/result.json"
  },
  "timings_ms": {"enhance": 4.1, "segment": 2.8, "clean": 1.6, "detect": 0.9, "decision": 0.05}
}
```

### 3. Run the Streamlit UI

In a second terminal (the API must be running):

```bash
streamlit run ui/streamlit_app.py
# Set API_URL to point at a non-default API host:
# API_URL=http://localhost:8000 streamlit run ui/streamlit_app.py
```

The UI uploads an image, calls `/detect`, and renders every pipeline stage
side by side with the decision panel.

### 4. Run the pipeline without the server

```bash
python scripts/run_sample.py datasets/samples/your_image.jpg
```

### 5. Run tests

```bash
pytest -q
```

## Configuration

All thresholds live in [`app/config/config.yaml`](app/config/config.yaml):
HSV ranges, morphology kernels, contour-area cutoffs, confidence
thresholds, and risk-level bands. Editing the YAML is enough — no Python
changes required. A few scalar paths (`OUTPUT_DIR`, `LOG_LEVEL`) can also
be overridden via environment variables; see [`.env.example`](.env.example).

## Future improvements

The architecture leaves room for, in increasing order of effort:

- **Better heuristics** — adaptive thresholding, illumination-aware HSV.
- **Deep segmentation** — UNet / DeepLab as a `SegmenterBase` subclass.
- **CNN / YOLO detector** — drop-in `DetectorBase` replacement.
- **ML decision maker** — replace `RuleBasedDecisionMaker` with a small
  classifier trained on detection features.
- **Video support** — fill in `app/video/` and add `VideoOrchestrator` +
  `POST /detect_video`. Strategy interfaces don't need to change.
- **Temporal smoothing** — `TemporalSmoother` (k-of-n voting) on per-frame
  decisions to suppress flicker.
- **Motion gating** — AND optical-flow masks with HSV masks to reject
  static red objects (signs, brake lights).

## Limitations

- Classical CV only: a red shirt, brake light, or sunset can trigger the
  fire detector. Confidence thresholds in `config.yaml` mitigate but do
  not eliminate this. Add the CNN detector or motion gating for production.
- Single-image only. Video endpoints are scaffolded but not implemented.
- HSV thresholds are tuned for daylight RGB. Night / IR imagery will need
  different ranges and probably a different segmenter.
