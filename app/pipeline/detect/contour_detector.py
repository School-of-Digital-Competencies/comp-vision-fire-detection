"""Shared contour-extraction logic used by fire and smoke detectors.

Subclasses define ``label`` and ``_score(image_bgr, bbox, area, mask) -> float``
to specialise the heuristic confidence calculation.
"""

from __future__ import annotations

from abc import abstractmethod

import cv2
import numpy as np

from app.pipeline.detect.base import DetectorBase
from app.schemas.detection import BBox, Detection, DetectionLabel


class ContourDetector(DetectorBase):
    """Common bbox / area extraction; specialised by subclasses."""

    label: DetectionLabel  # set by subclass

    def __init__(self, min_area: int = 300, min_confidence: float = 0.15) -> None:
        self.min_area = min_area
        self.min_confidence = min_confidence

    def detect(self, mask: np.ndarray, image_bgr: np.ndarray) -> list[Detection]:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: list[Detection] = []
        img_area = float(image_bgr.shape[0] * image_bgr.shape[1])

        for cnt in contours:
            area = int(cv2.contourArea(cnt))
            if area < self.min_area:
                continue
            x, y, w, h = cv2.boundingRect(cnt)
            if w <= 0 or h <= 0:
                continue
            confidence = self._score(image_bgr, mask, (x, y, w, h), area, img_area)
            if confidence < self.min_confidence:
                continue
            detections.append(
                Detection(
                    label=self.label,
                    bbox=BBox(x=int(x), y=int(y), w=int(w), h=int(h)),
                    area=area,
                    confidence=float(np.clip(confidence, 0.0, 1.0)),
                )
            )
        return detections

    @abstractmethod
    def _score(
        self,
        image_bgr: np.ndarray,
        mask: np.ndarray,
        bbox: tuple[int, int, int, int],
        area: int,
        image_area: float,
    ) -> float:
        """Return a heuristic confidence in [0, 1] for the candidate region."""
