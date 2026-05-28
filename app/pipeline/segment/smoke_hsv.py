"""HSV-threshold smoke segmenter.

Smoke is desaturated (low S) with mid-to-high brightness (V). We use a single
inRange call against ``hsv_lower`` and ``hsv_upper``.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np

from app.pipeline.segment.base import SegmenterBase


class HSVSmokeSegmenter(SegmenterBase):
    name = "smoke_hsv"

    def __init__(
        self,
        hsv_lower: Sequence[int],
        hsv_upper: Sequence[int],
    ) -> None:
        self._lower = np.asarray(hsv_lower, dtype=np.uint8)
        self._upper = np.asarray(hsv_upper, dtype=np.uint8)

    def segment(self, image_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        return cv2.inRange(hsv, self._lower, self._upper)
