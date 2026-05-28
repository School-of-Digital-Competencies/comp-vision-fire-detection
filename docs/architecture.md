# Architecture

## Pipeline shape

```
image → enhance → segment → clean → detect → decision
```

Each stage is its own sub-package under `app/pipeline/` with:

- a `base.py` defining an abstract strategy interface,
- one or more concrete strategies,
- `# FUTURE:` comments calling out where the next implementation slots in.

`app/pipeline/orchestrator.py` is the only place that knows the full pipeline
shape. `PipelineOrchestrator.from_settings()` builds every stage from
`app/config/config.yaml`, runs them in order, and returns a `PipelineResult`
holding every intermediate array plus a `Decision`.

## Stage extension cheatsheet

| Stage      | Interface                               | Add a new strategy by…                                                         |
|------------|------------------------------------------|---------------------------------------------------------------------------------|
| Enhance    | `EnhancerBase.apply(image)`              | Subclass + register in `enhance/pipeline.py::_REGISTRY`, list it in `config.yaml`. |
| Segment    | `SegmenterBase.segment(image)`           | Subclass; pass instance to `PipelineOrchestrator(...)` (or extend the factory). |
| Clean      | `CleanerBase.clean(mask)`                | Subclass; the orchestrator currently constructs `MorphologyCleaner` directly.  |
| Detect     | `DetectorBase.detect(mask, image)`       | Subclass `ContourDetector` (heuristic) or `DetectorBase` (e.g. YOLO/CNN).      |
| Decision   | `DecisionMakerBase.decide(detections)`   | Subclass; swap in the orchestrator factory.                                    |

## API layer

- `app/api/server.py` — app factory; mounts `outputs/` at `/static/`.
- `app/api/routes/detect.py` — POST `/detect`, single-image entrypoint.
- `app/api/routes/health.py` — GET `/health`.

The API layer is intentionally thin: it decodes the upload, calls the
orchestrator, hands the result to `ArtifactWriter`, and serializes the
`DetectResponse`. Business logic lives in `app/pipeline/` and `app/services/`.

## Output layout

Each `/detect` call writes:

```
outputs/
  run_<UTC>_<hex>/
    original.jpg
    enhanced.jpg
    fire_mask.png
    smoke_mask.png
    cleaned_fire_mask.png
    cleaned_smoke_mask.png
    detections.jpg
    result.json
```

`result.json` mirrors the `decision` + `detections` + `timings_ms` portions of
the API response.

## Future video support

`app/video/` is a scaffold. When video lands:

1. Implement `frame_extractor.py` to yield BGR frames from `cv2.VideoCapture`.
2. Add a `VideoOrchestrator` next to `PipelineOrchestrator` that runs the
   image pipeline per frame and feeds decisions through `TemporalSmoother`.
3. Use `motion_detection.py` to AND a motion mask with the SEGMENT output
   before `clean → detect`, removing static fire-colored objects (e.g. red
   signs).
4. Add `POST /detect_video` (and/or a WebSocket endpoint) in `app/api/routes/`.

None of `app/pipeline/` needs to change for video — that's the point of the
strategy interfaces.
