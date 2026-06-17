"""Single-image fire/smoke detection endpoint.

# FUTURE: video endpoints
# Add POST /detect_video that accepts a multipart video, drives the planned
# VideoOrchestrator (see app/video/), and streams per-frame decisions over
# Server-Sent Events or WebSockets.
"""

from __future__ import annotations

from pathlib import Path
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from loguru import logger

from app.config.settings import get_settings
from app.core.exceptions import InvalidImageError
from app.pipeline.orchestrator import PipelineOrchestrator
from app.pipeline.video_orchestrator import VideoOrchestrator
from app.schemas.response import DetectResponse, VideoDetectResponse
from app.services.artifact_writer import ArtifactWriter, VideoArtifactWriter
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


@router.post("/detect/batch", response_model=list[DetectResponse], tags=["detect"])
async def detect_batch(files: list[UploadFile] = File(...)) -> list[DetectResponse]:
    orchestrator = _get_orchestrator()
    writer = _get_writer()
    responses: list[DetectResponse] = []

    for file in files:
        raw = await file.read()
        try:
            image = decode_image_bytes(raw, file.filename)
        except InvalidImageError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Error processing '{file.filename}': {exc}",
            ) from exc

        result = orchestrator.run(image)
        run_id, artifacts = writer.write(result)

        logger.info(
            "Batch Run {} → file={} smoke={} risk={} conf={:.3f} ({} detections)",
            run_id,
            result.decision.fire_detected,
            result.decision.smoke_detected,
            result.decision.risk_level.value,
            result.decision.confidence,
            len(result.detections),
        )

        responses.append(
            DetectResponse(
                success=True,
                run_id=run_id,
                decision=result.decision,
                detections=result.detections,
                artifacts=artifacts,
                timings_ms=result.timings_ms,
            )
        )

    return responses


_video_orchestrator: VideoOrchestrator | None = None
_video_writer: VideoArtifactWriter | None = None


def _get_video_orchestrator() -> VideoOrchestrator:
    global _video_orchestrator
    if _video_orchestrator is None:
        orchestrator = _get_orchestrator()
        settings = get_settings()
        video_cfg = settings.raw.get("video", {})
        _video_orchestrator = VideoOrchestrator(
            orchestrator,
            target_fps=video_cfg.get("target_fps", 5.0),
            window=video_cfg.get("window", 5),
            k=video_cfg.get("k", 3),
            subtractor_type=video_cfg.get("subtractor_type", "mog2"),
            history=video_cfg.get("history", 100),
            var_threshold=video_cfg.get("var_threshold", 24.0),
            detect_shadows=video_cfg.get("detect_shadows", True),
            enable_flow_gating=video_cfg.get("enable_flow_gating", True),
            min_upward_speed=video_cfg.get("min_upward_speed", 0.5),
            min_upward_fraction=video_cfg.get("min_upward_fraction", 0.35),
        )
    return _video_orchestrator


def _get_video_writer() -> VideoArtifactWriter:
    global _video_writer
    if _video_writer is None:
        _video_writer = VideoArtifactWriter()
    return _video_writer


@router.post("/detect_video", response_model=VideoDetectResponse, tags=["detect"])
async def detect_video(file: UploadFile = File(...)) -> VideoDetectResponse:
    suffix = Path(file.filename).suffix.lower()
    if suffix not in (".mp4", ".avi", ".mov", ".mkv"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported video file type: {suffix}",
        )

    raw = await file.read()

    import tempfile
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(raw)
        tmp_path = Path(tmp.name)

    try:
        video_orchestrator = _get_video_orchestrator()
        writer = _get_video_writer()

        import time
        start_time = time.perf_counter()
        overall_decision, results = video_orchestrator.process_video(tmp_path)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        if not results:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Failed to read video frames. The file may be corrupt or empty.",
            )

        run_id, artifacts = writer.write_video(
            raw,
            file.filename,
            results,
            overall_decision,
            target_fps=video_orchestrator.target_fps or 5.0,
        )

        logger.info(
            "Video Run {} → fire={} smoke={} risk={} conf={:.3f} ({} frames)",
            run_id,
            overall_decision.fire_detected,
            overall_decision.smoke_detected,
            overall_decision.risk_level.value,
            overall_decision.confidence,
            len(results),
        )

        return VideoDetectResponse(
            success=True,
            run_id=run_id,
            decision=overall_decision,
            artifacts=artifacts,
            timings_ms={"video_processing": round(elapsed_ms, 3)},
        )
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

