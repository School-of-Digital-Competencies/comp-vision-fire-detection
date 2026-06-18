"""HTTP response schemas."""

from __future__ import annotations

from pydantic import BaseModel

from app.schemas.decision import Decision
from app.schemas.detection import Detection


class Artifacts(BaseModel):
    """URLs (relative to the API host) of every artifact written for a run."""

    original: str
    enhanced: str
    fire_mask: str
    smoke_mask: str
    cleaned_fire_mask: str
    cleaned_smoke_mask: str
    detection_visualization: str
    result_json: str


class DetectResponse(BaseModel):
    success: bool
    run_id: str
    decision: Decision
    detections: list[Detection]
    artifacts: Artifacts
    timings_ms: dict[str, float]


class HealthResponse(BaseModel):
    status: str


class VideoArtifacts(BaseModel):
    """URLs of video files and JSON outputs for a video run."""

    original_video: str
    annotated_video: str
    result_json: str
    best_fire_frame: str | None = None
    best_smoke_frame: str | None = None


class VideoDetectResponse(BaseModel):
    success: bool
    run_id: str
    decision: Decision
    artifacts: VideoArtifacts
    timings_ms: dict[str, float]
