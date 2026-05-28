"""Shared synthetic fixture images for pipeline tests.

Two 256×256 BGR images:

  * ``fire_image`` — dark gray scene with a saturated orange/red blob.
  * ``smoke_image`` — black scene with a desaturated mid-gray blob.

Both blobs are large enough to survive default min_component_area / min_area
thresholds in the YAML config.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest


_SIZE = 256


def _base_canvas(fill: tuple[int, int, int]) -> np.ndarray:
    img = np.zeros((_SIZE, _SIZE, 3), dtype=np.uint8)
    img[:] = fill
    return img


@pytest.fixture(scope="session")
def fire_image() -> np.ndarray:
    """Dark scene with a bright orange-red filled circle."""
    img = _base_canvas((20, 20, 20))  # near-black BGR
    cv2.circle(img, (_SIZE // 2, _SIZE // 2), 50, (0, 80, 240), thickness=-1)
    return img


@pytest.fixture(scope="session")
def smoke_image() -> np.ndarray:
    """Black scene with a desaturated mid-gray filled circle."""
    img = _base_canvas((0, 0, 0))
    cv2.circle(img, (_SIZE // 2, _SIZE // 2), 60, (170, 170, 170), thickness=-1)
    return img


@pytest.fixture(scope="session")
def empty_image() -> np.ndarray:
    """Plain dark scene with no fire/smoke-like content."""
    return _base_canvas((30, 30, 30))
