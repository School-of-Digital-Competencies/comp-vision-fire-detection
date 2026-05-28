"""Single-image fire/smoke detection endpoint.

# FUTURE: video endpoints
# Add POST /detect_video that accepts a multipart video, drives the planned
# VideoOrchestrator (see app/video/), and streams per-frame decisions over
# Server-Sent Events or WebSockets.
"""

from __future__ import annotations

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from loguru import logger

from app.core.exceptions import InvalidImageError
from app.pipeline.orchestrator import PipelineOrchestrator
from app.schemas.response import DetectResponse
from app.services.artifact_writer import ArtifactWriter
from app.services.image_io import decode_image_bytes


router = APIRouter()

# Constructed lazily so unit tests can override via dependency injection
# in the future without dragging the whole orchestrator at import time.
_orchestrator: PipelineOrchestrator | None = None
_writer: ArtifactWriter | None = None


def _get_orchestrator() -> PipelineOrchestrator:
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = PipelineOrchestrator.from_settings()
    return _orchestrator


def _get_writer() -> ArtifactWriter:
    global _writer
    if _writer is None:
        _writer = ArtifactWriter()
    return _writer


@router.post("/detect", response_model=DetectResponse, tags=["detect"])
async def detect(file: UploadFile = File(...)) -> DetectResponse:
    raw = await file.read()
    try:
        image = decode_image_bytes(raw, file.filename)
    except InvalidImageError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    orchestrator = _get_orchestrator()
    writer = _get_writer()

    result = orchestrator.run(image)
    run_id, artifacts = writer.write(result)

    logger.info(
        "Run {} → fire={} smoke={} risk={} conf={:.3f} ({} detections)",
        run_id,
        result.decision.fire_detected,
        result.decision.smoke_detected,
        result.decision.risk_level.value,
        result.decision.confidence,
        len(result.detections),
    )

    return DetectResponse(
        success=True,
        run_id=run_id,
        decision=result.decision,
        detections=result.detections,
        artifacts=artifacts,
        timings_ms=result.timings_ms,
    )
