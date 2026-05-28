"""Smoke tests for the SEGMENT stage."""

from __future__ import annotations

import numpy as np

from app.config.settings import get_settings
from app.pipeline.segment import HSVFireSegmenter, HSVSmokeSegmenter


def test_fire_segmenter_finds_orange_blob(fire_image: np.ndarray) -> None:
    cfg = get_settings().raw["segment"]["fire"]
    seg = HSVFireSegmenter(hsv_ranges=cfg["hsv_ranges"])
    mask = seg.segment(fire_image)
    assert mask.shape == fire_image.shape[:2]
    assert mask.dtype == np.uint8
    # The synthetic blob is ~50px radius; expect at least a few thousand pixels.
    assert (mask > 0).sum() > 1000


def test_smoke_segmenter_finds_gray_blob(smoke_image: np.ndarray) -> None:
    cfg = get_settings().raw["segment"]["smoke"]
    seg = HSVSmokeSegmenter(hsv_lower=cfg["hsv_lower"], hsv_upper=cfg["hsv_upper"])
    mask = seg.segment(smoke_image)
    assert mask.shape == smoke_image.shape[:2]
    assert (mask > 0).sum() > 1000


def test_fire_segmenter_quiet_on_empty_image(empty_image: np.ndarray) -> None:
    cfg = get_settings().raw["segment"]["fire"]
    seg = HSVFireSegmenter(hsv_ranges=cfg["hsv_ranges"])
    mask = seg.segment(empty_image)
    assert (mask > 0).sum() == 0
