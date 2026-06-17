"""Tests for video processing capabilities (orchestration, algorithms, and API endpoint)."""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.pipeline.orchestrator import PipelineOrchestrator
from app.pipeline.video_orchestrator import VideoOrchestrator
from app.schemas.decision import Decision, RiskLevel
from app.video.frame_extractor import extract_frames
from app.video.motion_detection import motion_mask
from app.video.temporal_analysis import TemporalSmoother, aggregate


@pytest.fixture(scope="session")
def synthetic_video_path() -> Path:
    """Creates a short 5-frame synthetic video for testing."""
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    tmp_path = Path(tmp.name)
    tmp.close()

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(tmp_path), fourcc, 5.0, (128, 128))
    try:
        for i in range(5):
            img = np.zeros((128, 128, 3), dtype=np.uint8)
            img[:] = (20, 20, 20)
            if i >= 2:
                # Add moving orange fire circle
                cv2.circle(img, (64 + i * 2, 64), 20, (0, 80, 240), -1)
            out.write(img)
    finally:
        out.release()

    yield tmp_path

    try:
        tmp_path.unlink(missing_ok=True)
    except Exception:
        pass


def test_frame_extractor(synthetic_video_path: Path) -> None:
    frames = list(extract_frames(synthetic_video_path, target_fps=5.0))
    assert len(frames) == 5
    assert all(f.shape == (128, 128, 3) for f in frames)


def test_motion_mask() -> None:
    f1 = np.zeros((128, 128, 3), dtype=np.uint8)
    f2 = np.zeros((128, 128, 3), dtype=np.uint8)
    # Draw a circle on f2 to simulate motion
    cv2.circle(f2, (64, 64), 20, (255, 255, 255), -1)

    mask = motion_mask(f1, f2)
    assert mask.shape == (128, 128)
    # Expect motion pixels to be segmented (at least some)
    assert (mask > 0).sum() > 0


def test_temporal_smoother() -> None:
    smoother = TemporalSmoother(window=3, k=2)

    d_none = Decision(fire_detected=False, smoke_detected=False, risk_level=RiskLevel.NONE, confidence=0.0)
    d_fire = Decision(fire_detected=True, smoke_detected=False, risk_level=RiskLevel.MEDIUM, confidence=0.6)

    # Window sizes:
    # 1st push: [d_fire] -> votes: 1 -> False
    s1 = smoother.push(d_fire)
    assert s1.fire_detected is False

    # 2nd push: [d_fire, d_fire] -> votes: 2 -> True
    s2 = smoother.push(d_fire)
    assert s2.fire_detected is True

    # 3rd push: [d_fire, d_fire, d_none] -> votes: 2 -> True
    s3 = smoother.push(d_none)
    assert s3.fire_detected is True

    # 4th push: [d_fire, d_none, d_none] -> votes: 1 -> False
    s4 = smoother.push(d_none)
    assert s4.fire_detected is False


def test_video_orchestrator(synthetic_video_path: Path) -> None:
    img_orchestrator = PipelineOrchestrator.from_settings()
    video_orchestrator = VideoOrchestrator(img_orchestrator, target_fps=5.0)

    decision, results = video_orchestrator.process_video(synthetic_video_path)
    assert len(results) == 5
    assert isinstance(decision, Decision)


def test_detect_video_endpoint(synthetic_video_path: Path) -> None:
    # Use a separate test client to avoid side effects
    from app.api.server import create_app
    from app.api.routes import detect as detect_module

    detect_module._orchestrator = None
    detect_module._writer = None

    client = TestClient(create_app())
    video_bytes = synthetic_video_path.read_bytes()

    resp = client.post(
        "/detect_video",
        files={"file": ("test_vid.mp4", io.BytesIO(video_bytes), "video/mp4")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["success"] is True
    assert "decision" in body
    assert "artifacts" in body
    assert "original_video" in body["artifacts"]
    assert "annotated_video" in body["artifacts"]
    assert "result_json" in body["artifacts"]
    assert "best_fire_frame" in body["artifacts"]
    assert "best_smoke_frame" in body["artifacts"]


def test_detect_video_endpoint_empty() -> None:
    from app.api.server import create_app
    client = TestClient(create_app())
    resp = client.post(
        "/detect_video",
        files={"file": ("empty.mp4", io.BytesIO(b""), "video/mp4")},
    )
    assert resp.status_code == 400
    assert "Failed to read video frames" in resp.json()["detail"]


def test_optical_flow() -> None:
    from app.video.optical_flow import calculate_dense_flow, verify_turbulent_upward_flow
    from app.schemas.detection import Detection, DetectionLabel, BBox
    
    # Create two frames: f1 is black, f2 has a moving circle upwards (dy < 0)
    f1 = np.zeros((128, 128), dtype=np.uint8)
    f2 = np.zeros((128, 128), dtype=np.uint8)
    
    cv2.circle(f1, (64, 64), 10, 255, -1)
    cv2.circle(f2, (64, 60), 10, 255, -1)  # moved up by 4 pixels (dy = -4)
    
    flow = calculate_dense_flow(f1, f2)
    assert flow.shape == (128, 128, 2)
    
    det = Detection(
        label=DetectionLabel.FIRE,
        bbox=BBox(x=50, y=45, w=30, h=30),
        area=100,
        confidence=0.8
    )
    
    is_valid, upward_frac = verify_turbulent_upward_flow(flow, det)
    # Since it moved up, it should be flagged as valid upward flow!
    assert is_valid is True
    assert upward_frac > 0.1


