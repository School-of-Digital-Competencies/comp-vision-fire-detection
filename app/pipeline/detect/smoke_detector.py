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
        hue_raw = hsv[..., 0][sel].astype(np.float32)
        sat_raw = hsv[..., 1][sel].astype(np.float32)
        val_raw = hsv[..., 2][sel].astype(np.float32)

        sat = sat_raw / 255.0
        val = val_raw / 255.0

        low_sat_score = float(1.0 - sat.mean())
        # Triangular preference around V≈0.65 (smoke is light gray, not jet black or white).
        bright_score = float(1.0 - min(abs(val.mean() - 0.65) / 0.65, 1.0))

        base_score = 0.4 * area_score + 0.35 * low_sat_score + 0.25 * bright_score

        # Identify pixels that are green (hue 35-85) or blue (hue 100-140) and have distinct color (sat > 15)
        is_green = (hue_raw >= 35) & (hue_raw <= 85)
        is_blue = (hue_raw >= 100) & (hue_raw <= 140)
        is_distinctly_colored = (is_green | is_blue) & (sat_raw > 15)

        colored_ratio = float(is_distinctly_colored.mean()) if is_distinctly_colored.size > 0 else 0.0

        # Check for structural straight lines (e.g. windows, beams, roof lines of buildings)
        # to filter out man-made grey/white constructions
        line_penalty = 0.0
        if roi_bgr.size > 0:
            gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
            edges = cv2.Canny(gray, 50, 150, apertureSize=3)
            lines = cv2.HoughLinesP(
                edges,
                rho=1,
                theta=np.pi / 180,
                threshold=30,
                minLineLength=25,
                maxLineGap=5,
            )
            if lines is not None and len(lines) > 0:
                # Scale penalty by the density of straight lines in the candidate region
                # More lines = higher penalty (up to 80% reduction)
                line_penalty = min(len(lines) * 0.15, 0.8)

        # Apply quadratic color penalty and line penalty
        final_score = base_score * ((1.0 - colored_ratio) ** 2) * (1.0 - line_penalty)
        return max(0.0, final_score)
