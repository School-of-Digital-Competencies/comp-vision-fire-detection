"""Unit and integration tests for the Historical Audit Logs features."""

from __future__ import annotations

import io
import os
import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    # Redirect outputs to a fresh tmp dir, then import the app.
    out = tmp_path_factory.mktemp("outputs")
    os.environ["OUTPUT_DIR"] = str(out)

    from app.config import settings as settings_module
    settings_module.get_settings.cache_clear()

    from app.api import server as server_module
    from app.api.routes import detect as detect_module

    detect_module._orchestrator = None
    detect_module._writer = None

    app = server_module.create_app()
    return TestClient(app)


def _encode_fire_png() -> bytes:
    import cv2
    import numpy as np
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[:] = (20, 20, 20)
    cv2.circle(img, (128, 128), 50, (0, 80, 240), thickness=-1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_audit_logs_empty(client: TestClient) -> None:
    # Clear any previous runs logged during test_api.py run
    client.delete("/audit_logs")

    # Verify initial stats are empty
    resp = client.get("/audit_logs/stats")
    assert resp.status_code == 200
    stats = resp.json()
    assert stats["total_runs"] == 0
    assert stats["fire_detections"] == 0
    assert stats["smoke_detections"] == 0

    # Verify logs query returns an empty list
    resp = client.get("/audit_logs")
    assert resp.status_code == 200
    logs = resp.json()
    assert len(logs) == 0


def test_audit_logging_on_detect(client: TestClient) -> None:
    png = _encode_fire_png()
    # Call detection
    resp = client.post(
        "/detect",
        files={"file": ("test_fire.png", io.BytesIO(png), "image/png")},
    )
    assert resp.status_code == 200
    body = resp.json()
    run_id = body["run_id"]

    # Verify log entry exists in database
    resp = client.get("/audit_logs")
    assert resp.status_code == 200
    logs = resp.json()
    assert len(logs) == 1
    assert logs[0]["run_id"] == run_id
    assert logs[0]["filename"] == "test_fire.png"
    assert logs[0]["type"] == "image"
    assert logs[0]["fire_detected"] is True
    assert logs[0]["preview_url"] is not None
    assert "/static/" in logs[0]["preview_url"]
    assert run_id in logs[0]["preview_url"]

    # Verify stats aggregates are updated
    resp = client.get("/audit_logs/stats")
    assert resp.status_code == 200
    stats = resp.json()
    assert stats["total_runs"] == 1
    assert stats["fire_detections"] == 1


def test_audit_logging_clear(client: TestClient) -> None:
    # Clear logs
    resp = client.delete("/audit_logs")
    assert resp.status_code == 200
    assert resp.json()["status"] == "success"

    # Verify database is empty again
    resp = client.get("/audit_logs/stats")
    assert resp.status_code == 200
    assert resp.json()["total_runs"] == 0
