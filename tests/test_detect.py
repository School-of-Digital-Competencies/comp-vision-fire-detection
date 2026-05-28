"""Smoke tests for the DETECT stage."""

from __future__ import annotations

import cv2
import numpy as np

from app.config.settings import get_settings
from app.pipeline.clean import MorphologyCleaner
from app.pipeline.detect import FireDetector, SmokeDetector
from app.pipeline.segment import HSVFireSegmenter, HSVSmokeSegmenter
from app.schemas.detection import DetectionLabel


def test_fire_detector_emits_bbox(fire_image: np.ndarray) -> None:
    cfg = get_settings().raw
    seg = HSVFireSegmenter(hsv_ranges=cfg["segment"]["fire"]["hsv_ranges"])
    cleaner = MorphologyCleaner(**cfg["clean"])
    detector = FireDetector(min_area=200, min_confidence=0.05)

    mask = cleaner.clean(seg.segment(fire_image))
    detections = detector.detect(mask, fire_image)
    assert len(detections) >= 1
    assert all(d.label == DetectionLabel.FIRE for d in detections)
    d = detections[0]
    assert d.bbox.w > 0 and d.bbox.h > 0
    assert 0.0 <= d.confidence <= 1.0


def test_smoke_detector_emits_bbox(smoke_image: np.ndarray) -> None:
    cfg = get_settings().raw
    seg = HSVSmokeSegmenter(
        hsv_lower=cfg["segment"]["smoke"]["hsv_lower"],
        hsv_upper=cfg["segment"]["smoke"]["hsv_upper"],
    )
    cleaner = MorphologyCleaner(**cfg["clean"])
    detector = SmokeDetector(min_area=200, min_confidence=0.05)

    mask = cleaner.clean(seg.segment(smoke_image))
    detections = detector.detect(mask, smoke_image)
    assert len(detections) >= 1
    assert all(d.label == DetectionLabel.SMOKE for d in detections)


def test_fire_detector_quiet_on_empty_mask() -> None:
    detector = FireDetector(min_area=200, min_confidence=0.05)
    blank_mask = np.zeros((128, 128), dtype=np.uint8)
    blank_img = np.zeros((128, 128, 3), dtype=np.uint8)
    assert detector.detect(blank_mask, blank_img) == []
