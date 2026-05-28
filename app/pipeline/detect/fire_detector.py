"""Heuristic fire detector.

Confidence blends:
  * relative area (larger blob → higher confidence, capped)
  * mean saturation in the masked region (fire = saturated colors)
  * mean redness in the masked region (R - max(G,B) normalized)
"""

from __future__ import annotations

import cv2
import numpy as np

from app.pipeline.detect.contour_detector import ContourDetector
from app.schemas.detection import DetectionLabel


class FireDetector(ContourDetector):
    name = "fire"
    label = DetectionLabel.FIRE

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

        # Relative-area component: square-root keeps small fires from being trivially low.
        area_score = float(np.sqrt(min(area / image_area, 0.25) / 0.25))

        # Saturation component
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        sel = roi_mask > 0
        if not sel.any():
            return 0.0
        sat_score = float(hsv[..., 1][sel].mean()) / 255.0

        # Redness component
        b = roi_bgr[..., 0].astype(np.int32)
        g = roi_bgr[..., 1].astype(np.int32)
        r = roi_bgr[..., 2].astype(np.int32)
        red_diff = np.clip(r - np.maximum(g, b), 0, 255)
        red_score = float(red_diff[sel].mean()) / 255.0

        return 0.4 * area_score + 0.3 * sat_score + 0.3 * red_score
