"""Heuristic smoke detector.

Confidence blends:
  * relative area (smoke is usually larger than fire)
  * low-saturation score (1 - mean S)
  * mid-range brightness score (penalises pure black or pure white)
"""

from __future__ import annotations

import cv2
import numpy as np

from app.pipeline.detect.contour_detector import ContourDetector
from app.schemas.detection import DetectionLabel


class SmokeDetector(ContourDetector):
    name = "smoke"
    label = DetectionLabel.SMOKE

    def _score(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        bbox: tuple[int, int, int, int],
        area: int,
        image_area: float,
    ) -> float:
        x, y, w, h = bbox
        roi_bgr = image_bgr[y : y + h, x : x + w]
        roi_mask = mask[y : y + h, x : x + w]
        if roi_bgr.size == 0 or roi_mask.size == 0:
            return 0.0

        sel = roi_mask > 0
        if not sel.any():
            return 0.0

        area_score = float(np.sqrt(min(area / image_area, 0.30) / 0.30))

        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        sat = hsv[..., 1][sel].astype(np.float32) / 255.0
        val = hsv[..., 2][sel].astype(np.float32) / 255.0

        low_sat_score = float(1.0 - sat.mean())
        # Triangular preference around V≈0.65 (smoke is light gray, not jet black or white).
        bright_score = float(1.0 - min(abs(val.mean() - 0.65) / 0.65, 1.0))

        return 0.4 * area_score + 0.35 * low_sat_score + 0.25 * bright_score
