"""Smoke tests for the CLEAN stage."""

from __future__ import annotations

import cv2
import numpy as np

from app.pipeline.clean import MorphologyCleaner


def test_morphology_removes_small_noise() -> None:
    """An isolated 1-pixel blob should be removed; a large blob should survive."""
    mask = np.zeros((128, 128), dtype=np.uint8)
    mask[10, 10] = 255  # isolated noise pixel
    cv2.circle(mask, (64, 64), 20, 255, thickness=-1)  # large blob

    cleaner = MorphologyCleaner(open_kernel=3, close_kernel=5, min_component_area=50)
    cleaned = cleaner.clean(mask)

    assert cleaned.dtype == np.uint8
    assert cleaned[10, 10] == 0
    assert cleaned[64, 64] == 255


def test_morphology_handles_empty_mask() -> None:
    cleaner = MorphologyCleaner()
    out = cleaner.clean(np.zeros((64, 64), dtype=np.uint8))
    assert out.shape == (64, 64)
    assert (out > 0).sum() == 0
