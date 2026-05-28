# Fire / Smoke Detection — Computer Vision Course Project Template

## Goal

Create a **production-like Computer Vision project template** for the course project:

> **Fire / Smoke Detection — Detect fire or smoke based on color and movement patterns**

The system must follow the required CV pipeline:

```text
image → enhance → segment → clean → detect → decision
```

The project must be implemented in **Python** as a simple **API service**:

* Client sends an image via API
* API returns:

  * fire/smoke detection result
  * confidence score
  * visualization outputs
  * pipeline stage images

At this stage, implement:

* **Single image processing only**
* Video / multi-frame support should be scaffolded for future extension
* Optional lightweight UI is allowed but should remain separate from the core API

---

# IMPORTANT ARCHITECTURAL REQUIREMENTS

Claude MUST explicitly design the project so that **future implementations can easily replace or extend individual pipeline stages**.

Each pipeline stage MUST:

* exist in its own module/package
* have a clean interface
* be independently testable
* support future swapping of algorithms

The architecture MUST make it obvious where future implementations should be added.

For example:

```text
pipeline/
    enhance/
        base.py
        clahe.py
        gamma.py

    segment/
        base.py
        hsv_threshold.py
        adaptive_threshold.py

    clean/
        morphology.py

    detect/
        fire_detector.py
        smoke_detector.py

    decision/
        rules.py
```

The code should clearly indicate:

* where to add future ML models
* where to add video processing
* where temporal logic would be inserted later
* where future datasets and training scripts would live

Use comments like:

```python
# FUTURE:
# Replace heuristic detector with CNN/YOLO model
```

---

# PRIMARY TECHNOLOGY STACK

Use:

* Python 3.11+
* FastAPI
* OpenCV
* NumPy
* Pydantic
* Uvicorn

Optional:

* Streamlit or Gradio (ONLY as optional UI)
* pytest
* loguru

Do NOT use heavy ML frameworks initially unless absolutely necessary.

The first implementation should focus on:

* classical computer vision
* HSV color segmentation
* morphology
* contour analysis
* heuristic decision logic

---

# PROJECT REQUIREMENTS

## Mandatory Pipeline

Implement all stages:

## 1. IMAGE INPUT

Input:

* image upload via REST API

Supported formats:

* JPG
* PNG
* JPEG

---

## 2. ENHANCE

Purpose:

Improve image quality before segmentation.

Implement:

* Gaussian blur
* CLAHE
* optional gamma correction

Expected output:

* enhanced image

IMPORTANT:

Create a strategy-style architecture so additional enhancement algorithms can easily be added later.

---

## 3. SEGMENT

Purpose:

Extract candidate fire/smoke regions.

Implement:

### Fire segmentation

Use HSV color thresholds for:

* orange
* red
* yellow

### Smoke segmentation

Use:

* low saturation
* gray/white regions
* brightness filtering

Expected output:

* binary masks

IMPORTANT:

Explicitly separate:

* fire segmentation logic
* smoke segmentation logic

Future implementations should support:

* semantic segmentation models
* deep learning masks

---

## 4. CLEAN

Purpose:

Remove noise and artifacts.

Implement:

* erosion
* dilation
* opening
* closing
* connected component filtering

Expected output:

* cleaned masks

IMPORTANT:

Morphology parameters should be configurable.

---

## 5. DETECT

Purpose:

Detect actual fire/smoke objects.

Implement:

* contour extraction
* bounding boxes
* contour area filtering
* shape heuristics

Detection output should include:

```json
{
  "label": "fire",
  "bbox": [x, y, w, h],
  "area": 1234,
  "confidence": 0.81
}
```

IMPORTANT:

Create detector interfaces that can later support:

* YOLO
* CNN classifiers
* temporal tracking
* optical flow
* video processing

---

## 6. DECISION

Purpose:

Produce final automatic result.

Example:

```json
{
  "fire_detected": true,
  "smoke_detected": false,
  "risk_level": "high",
  "confidence": 0.87
}
```

Decision logic should be centralized.

IMPORTANT:

Make it easy to replace rule-based logic later with:

* ML classifier
* ensemble logic
* temporal voting
* multi-frame confidence aggregation

---

# API REQUIREMENTS

Create REST API using FastAPI.

---

## Endpoint

### POST `/detect`

Input:

* multipart/form-data
* uploaded image

Response:

```json
{
  "success": true,
  "decision": {
    "fire_detected": true,
    "smoke_detected": false,
    "risk_level": "high",
    "confidence": 0.87
  },
  "detections": [],
  "artifacts": {
    "enhanced_image": "...",
    "segmentation_mask": "...",
    "cleaned_mask": "...",
    "detection_visualization": "..."
  }
}
```

---

## Health endpoint

### GET `/health`

Response:

```json
{
  "status": "ok"
}
```

---

# REQUIRED OUTPUTS

For every processed image, save:

* original image
* enhanced image
* segmentation mask
* cleaned mask
* final detection visualization
* JSON decision result

Store outputs under:

```text
outputs/
    run_timestamp/
```

---

# PROJECT STRUCTURE

Generate a clean scalable structure:

```text
project_root/
│
├── app/
│   ├── api/
│   ├── core/
│   ├── pipeline/
│   │   ├── enhance/
│   │   ├── segment/
│   │   ├── clean/
│   │   ├── detect/
│   │   ├── decision/
│   │   └── orchestrator.py
│   │
│   ├── schemas/
│   ├── services/
│   ├── utils/
│   └── config/
│
├── datasets/
│   ├── raw/
│   ├── processed/
│   └── samples/
│
├── outputs/
├── tests/
├── docs/
├── scripts/
│
├── requirements.txt
├── README.md
├── .env.example
└── main.py
```

---

# FUTURE VIDEO SUPPORT (IMPORTANT)

Even though initial implementation is image-only, architecture MUST include placeholders for:

```text
video/
    frame_extractor.py
    temporal_analysis.py
    motion_detection.py
```

Add comments describing:

* where motion analysis would be added
* where optical flow would be inserted
* where frame buffering would happen
* where temporal smoothing would be implemented

---

# OPTIONAL UI

UI should be OPTIONAL and separated from API.

Possible implementation:

* Streamlit
* Gradio

UI should:

* upload image
* display intermediate pipeline stages
* show final decision

IMPORTANT:

Do NOT tightly couple UI with backend logic.

---

# CONFIGURATION REQUIREMENTS

Use centralized config:

```python
settings.py
```

Parameters should include:

* HSV thresholds
* morphology kernel sizes
* contour thresholds
* confidence thresholds
* output paths

---

# TESTING REQUIREMENTS

Add basic tests for:

* API endpoint
* image processing pipeline
* segmentation outputs
* decision logic

Use pytest.

---

# DOCUMENTATION REQUIREMENTS

Generate a high-quality README including:

* project overview
* architecture
* pipeline explanation
* setup instructions
* API examples
* future improvements
* limitations
* screenshots/examples

---

# CODE QUALITY REQUIREMENTS

Code must:

* use typing
* include docstrings
* follow clean architecture principles
* avoid monolithic scripts
* separate business logic from API layer

---

# IMPORTANT IMPLEMENTATION NOTES

The project is for a Computer Vision course.

The pipeline MUST visibly demonstrate:

```text
image → enhance → segment → clean → detect → decision
```

The architecture itself is part of the evaluation.

The project should look like a strong semester CV project that can later evolve into:

* real-time fire detection
* video surveillance
* deep learning detection
* smart monitoring systems

---

# EXPECTED DELIVERABLES

Claude should generate:

1. Full project structure
2. Boilerplate code
3. FastAPI service
4. CV pipeline implementation
5. Config system
6. Sample tests
7. README
8. Example request/response
9. Placeholder extension points
10. Comments explaining future improvements

---

# IMPORTANT

Do NOT generate everything in a single huge file.

Generate:

* modular code
* scalable architecture
* maintainable project layout
* extensible pipeline abstractions

The project must feel like a real engineering-grade starter template.
