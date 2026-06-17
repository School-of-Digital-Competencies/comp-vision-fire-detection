"""End-to-end smoke tests for the FastAPI service.

Uses an in-memory PNG so we don't depend on any sample assets being present.
``output_dir`` is redirected to a tmp_path via env var before the app is
imported, so test runs don't pollute the real outputs/ directory.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient


def _encode_fire_png() -> bytes:
    img = np.zeros((256, 256, 3), dtype=np.uint8)
    img[:] = (20, 20, 20)
    cv2.circle(img, (128, 128), 50, (0, 80, 240), thickness=-1)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> TestClient:
    # Redirect outputs to a fresh tmp dir, then import the app.
    out = tmp_path_factory.mktemp("outputs")
    import os

    os.environ["OUTPUT_DIR"] = str(out)

    # Ensure cached settings + lazily-built singletons reset.
    from app.config import settings as settings_module

    settings_module.get_settings.cache_clear()

    from app.api import server as server_module
    from app.api.routes import detect as detect_module

    detect_module._orchestrator = None
    detect_module._writer = None

    app = server_module.create_app()
    return TestClient(app)


def test_health(client: TestClient) -> None:
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_detect_with_fire_like_image(client: TestClient) -> None:
    png = _encode_fire_png()
    resp = client.post(
        "/detect",
        files={"file": ("fire.png", io.BytesIO(png), "image/png")},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["success"] is True
    assert "decision" in body and "detections" in body and "artifacts" in body
    # All artifact URLs should start with the configured static prefix.
    for url in body["artifacts"].values():
        assert url.startswith("/static/")


def test_detect_rejects_non_image() -> None:
    # Use a separate client so we don't leak state.
    from app.api.server import create_app

    client = TestClient(create_app())
    resp = client.post(
        "/detect",
        files={"file": ("note.txt", io.BytesIO(b"not an image"), "text/plain")},
    )
    assert resp.status_code == 400


def test_detect_batch_endpoint(client: TestClient) -> None:
    png1 = _encode_fire_png()
    png2 = _encode_fire_png()

    resp = client.post(
        "/detect/batch",
        files=[
            ("files", ("fire1.png", io.BytesIO(png1), "image/png")),
            ("files", ("fire2.png", io.BytesIO(png2), "image/png")),
        ],
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert isinstance(body, list)
    assert len(body) == 2
    for item in body:
        assert item["success"] is True
        assert "decision" in item and "detections" in item and "artifacts" in item
        for url in item["artifacts"].values():
            assert url.startswith("/static/")

